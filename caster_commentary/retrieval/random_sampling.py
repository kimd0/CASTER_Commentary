from __future__ import annotations

import logging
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
import random


@dataclass
class CorpusIndex:
    """A lightweight index of ingested documents for random retrieval."""

    all_ids: List[str]
    by_tag: Dict[str, List[str]]
    all_ids_with_answer: List[str]
    by_tag_with_answer: Dict[str, List[str]]
    id_to_match_id: Dict[str, str]


def build_corpus_index(
    *,
    splits: Sequence[Tuple[str, str]],
    context_mode: str,
) -> CorpusIndex:
    """Build a lightweight pool of doc IDs for random retrieval."""

    all_ids: List[str] = []
    by_tag: Dict[str, List[str]] = {}
    all_ids_with_answer: List[str] = []
    by_tag_with_answer: Dict[str, List[str]] = {}
    id_to_match: Dict[str, str] = {}

    for split_name, file_path in splits:
        for line_no, entry in iter_jsonl(file_path):
            tag = entry.get("tag", "UNKNOWN")
            if tag == "UNKNOWN":
                continue

            ctx = build_input_text(entry, mode=context_mode)
            if not ctx:
                continue

            _id = make_id(split_name, entry, line_no)
            all_ids.append(_id)
            by_tag.setdefault(str(tag), []).append(_id)

            c = get_str(entry, "commentary")
            r = get_str(entry, "refined_commentary")
            has_answer = bool(c or r)
            if has_answer:
                all_ids_with_answer.append(_id)
                by_tag_with_answer.setdefault(str(tag), []).append(_id)

            id_to_match[_id] = get_match_id(entry)

    return CorpusIndex(
        all_ids=all_ids,
        by_tag=by_tag,
        all_ids_with_answer=all_ids_with_answer,
        by_tag_with_answer=by_tag_with_answer,
        id_to_match_id=id_to_match,
    )


def retrieve_random(
    queries,
    config: RetrievalConfig,
    collection,
    batch_size: int,
    corpus_index: Optional[CorpusIndex],
) -> Dict[int, List[Dict]]:
    results_by_idx: Dict[int, List[Dict]] = {}
    if corpus_index is None:
        raise ValueError(
            "retrieval.mode is 'random' but corpus_index is not provided. "
            "Build it via build_corpus_index() and pass it to build_retrieval_dump()."
        )

    def _pool_for(tag: Optional[str]) -> List[str]:
        if config.filter_same_tag and tag:
            if config.require_answer:
                return corpus_index.by_tag_with_answer.get(tag, [])
            return corpus_index.by_tag.get(tag, [])
        if config.require_answer:
            return corpus_index.all_ids_with_answer
        return corpus_index.all_ids

    def _sample_ids(*, pool: List[str], q_match: str) -> List[str]:
        if not pool:
            return []

        k = int(config.top_k)
        over = max(0, int(config.overfetch))
        target = k
        seen = set()
        out: List[str] = []

        max_trials = 8
        trials = 0
        remaining_pool = pool
        while len(out) < target and trials < max_trials:
            trials += 1
            need = target - len(out)
            sample_n = min(len(remaining_pool), need + over)
            if sample_n <= 0:
                break

            if sample_n >= len(remaining_pool):
                cand_ids = list(remaining_pool)
                random.shuffle(cand_ids)
            else:
                cand_ids = random.sample(remaining_pool, sample_n)

            for _id in cand_ids:
                if _id in seen:
                    continue
                if config.exclude_same_match and q_match:
                    cm = corpus_index.id_to_match_id.get(_id, "")
                    if cm and cm == q_match:
                        continue
                seen.add(_id)
                out.append(_id)
                if len(out) >= target:
                    break

            if sample_n >= len(remaining_pool):
                break

        return out[:target]

    def _random_retrieve_for_batches(idxs: List[int], tag: Optional[str]) -> None:
        pool = _pool_for(tag)
        if not pool:
            for qi in idxs:
                results_by_idx[qi] = []
            return

        for batch_idxs in tqdm(
            list(iter_chunks(idxs, batch_size)), desc=f"Random[{tag or 'ALL'}]", unit="batch"
        ):
            sampled_per_q: Dict[int, List[str]] = {}
            all_ids: List[str] = []
            for qi in batch_idxs:
                q = queries[qi]
                sids = _sample_ids(pool=pool, q_match=q.get("q_match", ""))
                sampled_per_q[qi] = sids
                all_ids.extend(sids)

            uniq = list(dict.fromkeys(all_ids))
            id_to_doc, id_to_md = fetch_examples(collection, uniq)

            for qi in batch_idxs:
                q = queries[qi]
                q_match = q.get("q_match", "")
                retrieved: List[Dict] = []
                for _id in sampled_per_q.get(qi, []):
                    md = id_to_md.get(_id) or {}
                    doc = id_to_doc.get(_id, "")
                    cand_match = get_match_id(md)

                    if (
                        config.exclude_same_match
                        and q_match
                        and cand_match
                        and (q_match == cand_match)
                    ):
                        continue

                    c, r = pick_commentary(md)
                    if config.require_answer and (not c and not r):
                        continue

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
                            "tag": get_str(md, "tag") or "",
                            "split": get_str(md, "split") or "",
                            "match_id": cand_match,
                            "seg_index": get_seg_index(md),
                            "context": context,
                            "answer": answer,
                            "commentary": c,
                            "refined_commentary": r,
                        }
                    )
                    if len(retrieved) >= config.top_k:
                        break

                results_by_idx[qi] = retrieved

    if config.filter_same_tag:
        by_tag: Dict[str, List[int]] = {}
        for i, q in enumerate(queries):
            by_tag.setdefault(q["tag"], []).append(i)
        for tag, idxs in by_tag.items():
            logger.info("Random retrieval (filter_same_tag=ON) tag=%s queries=%d", tag, len(idxs))
            _random_retrieve_for_batches(idxs, tag)
    else:
        all_idxs = list(range(len(queries)))
        logger.info("Random retrieval (filter_same_tag=OFF) queries=%d", len(all_idxs))
        _random_retrieve_for_batches(all_idxs, None)

    return results_by_idx
