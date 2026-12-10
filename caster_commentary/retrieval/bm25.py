from __future__ import annotations

import heapq
import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from tqdm import tqdm

from caster_commentary.data.records import iter_chunks, iter_jsonl
from caster_commentary.data.segment_context import (
    build_input_text,
    get_match_id,
    get_seg_index,
    get_str,
    make_id,
    pick_answer,
    pick_commentary,
    reconstruct_context_from_meta,
)
from caster_commentary.experiments.settings import RetrievalConfig

from .chroma_index import fetch_examples

logger = logging.getLogger(__name__)


@dataclass
class BM25Index:
    """A lightweight BM25 inverted index over the ingested contexts."""

    doc_ids: List[str]
    doc_lens: List[int]
    avgdl: float
    df: Dict[str, int]
    postings: Dict[str, List[Tuple[int, int]]]
    tags: List[str]
    match_ids: List[str]
    has_answer: List[bool]

    k1: float = 1.5
    b: float = 0.75

    def idf(self, term: str) -> float:
        n = len(self.doc_ids)
        df = float(self.df.get(term, 0))
        return math.log((n - df + 0.5) / (df + 0.5) + 1.0)


def _bm25_tokenize(text: str) -> List[str]:
    return [t for t in (text or "").lower().split() if t]


def build_bm25_index(
    *,
    splits: Sequence[Tuple[str, str]],
    context_mode: str,
) -> BM25Index:
    """Build a BM25 inverted index from the same JSONL splits used for ingestion."""

    doc_ids: List[str] = []
    doc_lens: List[int] = []
    tags: List[str] = []
    match_ids: List[str] = []
    has_answer: List[bool] = []

    df: Dict[str, int] = {}
    postings: Dict[str, List[Tuple[int, int]]] = {}

    total_len = 0

    for split_name, file_path in splits:
        for line_no, entry in iter_jsonl(file_path):
            tag = entry.get("tag", "UNKNOWN")
            if tag == "UNKNOWN":
                continue

            ctx = build_input_text(entry, mode=context_mode)
            if not ctx:
                continue

            _id = make_id(split_name, entry, line_no)

            toks = _bm25_tokenize(ctx)
            if not toks:
                continue

            doc_idx = len(doc_ids)
            doc_ids.append(_id)
            dl = len(toks)
            doc_lens.append(dl)
            total_len += dl

            t = str(tag)
            tags.append(t)
            match_ids.append(get_match_id(entry))

            c = get_str(entry, "commentary")
            r = get_str(entry, "refined_commentary")
            has_answer.append(bool(c or r))

            tf: Dict[str, int] = {}
            for tok in toks:
                tf[tok] = tf.get(tok, 0) + 1

            for term, freq in tf.items():
                df[term] = df.get(term, 0) + 1
                postings.setdefault(term, []).append((doc_idx, int(freq)))

    n_docs = len(doc_ids)
    avgdl = (float(total_len) / float(n_docs)) if n_docs > 0 else 0.0

    return BM25Index(
        doc_ids=doc_ids,
        doc_lens=doc_lens,
        avgdl=avgdl,
        df=df,
        postings=postings,
        tags=tags,
        match_ids=match_ids,
        has_answer=has_answer,
    )


def retrieve_bm25(
    queries, config: RetrievalConfig, collection, batch_size: int, bm25_index: Optional[BM25Index]
) -> Dict[int, List[Dict]]:
    results_by_idx: Dict[int, List[Dict]] = {}
    if bm25_index is None:
        raise ValueError(
            "retrieval.mode is 'bm25' but bm25_index is not provided. "
            "Build it via build_bm25_index() and pass it to build_retrieval_dump()."
        )

    def _bm25_scores_for_query(q_text: str) -> Dict[int, float]:
        toks = _bm25_tokenize(q_text)
        if not toks:
            return {}

        qtf: Dict[str, int] = {}
        for t in toks:
            qtf[t] = qtf.get(t, 0) + 1

        scores: Dict[int, float] = {}
        avgdl = bm25_index.avgdl
        k1 = bm25_index.k1
        b = bm25_index.b

        for term, _ in qtf.items():
            plist = bm25_index.postings.get(term)
            if not plist:
                continue
            idf = bm25_index.idf(term)
            for doc_idx, tf in plist:
                dl = bm25_index.doc_lens[doc_idx]
                denom = tf + k1 * (1.0 - b + b * (float(dl) / max(avgdl, 1e-9)))
                score = idf * (tf * (k1 + 1.0)) / max(denom, 1e-9)
                scores[doc_idx] = scores.get(doc_idx, 0.0) + score

        return scores

    def _eligible(doc_idx: int, *, q_tag: str, q_match: str) -> bool:
        if config.filter_same_tag and q_tag:
            if bm25_index.tags[doc_idx] != q_tag:
                return False
        if config.exclude_same_match and q_match:
            cm = bm25_index.match_ids[doc_idx]
            if cm and cm == q_match:
                return False
        if config.require_answer and (not bm25_index.has_answer[doc_idx]):
            return False
        return True

    def _retrieve_for_batch(batch_idxs: List[int]) -> None:
        cand_doc_idxs_per_q: Dict[int, List[Tuple[int, float]]] = {}
        all_ids: List[str] = []

        for qi in batch_idxs:
            q = queries[qi]
            scores = _bm25_scores_for_query(q["retrieval_ctx"])
            if not scores:
                cand_doc_idxs_per_q[qi] = []
                continue

            take_n = int(config.top_k) + max(0, int(config.overfetch))
            top = heapq.nlargest(take_n, scores.items(), key=lambda x: x[1])

            q_tag = q.get("tag", "")
            q_match = q.get("q_match", "")
            filtered: List[Tuple[int, float]] = []
            for doc_idx, sc in top:
                if _eligible(doc_idx, q_tag=q_tag, q_match=q_match):
                    filtered.append((doc_idx, float(sc)))
                if len(filtered) >= int(config.top_k):
                    break

            cand_doc_idxs_per_q[qi] = filtered
            for doc_idx, _ in filtered:
                all_ids.append(bm25_index.doc_ids[doc_idx])

        uniq = list(dict.fromkeys(all_ids))
        id_to_doc, id_to_md = fetch_examples(collection, uniq)

        for qi in batch_idxs:
            q = queries[qi]
            retrieved: List[Dict] = []
            for doc_idx, sc in cand_doc_idxs_per_q.get(qi, []):
                _id = bm25_index.doc_ids[doc_idx]
                md = id_to_md.get(_id) or {}
                doc = id_to_doc.get(_id, "")

                c, r = pick_commentary(md)
                answer = pick_answer(
                    md, config.answer_key_priority or ["commentary", "refined_commentary"]
                )
                context = reconstruct_context_from_meta(
                    md, fallback_doc=(doc or ""), mode=config.example_context_mode
                )

                retrieved.append(
                    {
                        "id": _id,
                        "distance": None,
                        "score": float(sc),
                        "tag": get_str(md, "tag") or "",
                        "split": get_str(md, "split") or "",
                        "match_id": get_match_id(md),
                        "seg_index": get_seg_index(md),
                        "context": context,
                        "answer": answer,
                        "commentary": c,
                        "refined_commentary": r,
                    }
                )

            results_by_idx[qi] = retrieved

    all_idxs = list(range(len(queries)))
    for batch_idxs in tqdm(list(iter_chunks(all_idxs, batch_size)), desc="BM25", unit="batch"):
        _retrieve_for_batch(batch_idxs)

    return results_by_idx
