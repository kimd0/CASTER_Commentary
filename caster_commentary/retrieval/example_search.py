"""Select historical cases by semantic similarity, random sampling or BM25."""
from __future__ import annotations

import logging
import random
from typing import Dict, List, Optional

from tqdm import tqdm

from caster_commentary.data.records import iter_chunks
from caster_commentary.data.segment_context import (
    build_input_text,
    get_match_id,
    get_seg_index,
    get_str,
    pick_answer,
    pick_commentary,
    reconstruct_context_from_meta,
)
from caster_commentary.experiments.settings import RetrievalConfig

from .bm25 import BM25Index, retrieve_bm25
from .random_sampling import CorpusIndex, retrieve_random

logger = logging.getLogger(__name__)


def _sample_queries_by_ratio(queries: List[Dict], *, ratio: float, seed: int) -> List[Dict]:
    try:
        ratio = float(ratio)
    except Exception:
        ratio = 1.0

    if ratio <= 0.0 or ratio >= 1.0 or len(queries) <= 1:
        return queries

    rng = random.Random(int(seed))
    by_tag: Dict[str, List[Dict]] = {}
    for q in queries:
        by_tag.setdefault(str(q.get("tag") or ""), []).append(q)

    sampled: List[Dict] = []
    for tag, items in by_tag.items():
        if not items:
            continue
        take = int(round(len(items) * ratio))
        take = max(1, take)
        take = min(len(items), take)
        idxs = list(range(len(items)))
        rng.shuffle(idxs)
        chosen = [items[i] for i in idxs[:take]]
        chosen.sort(key=lambda x: int(x.get("line_no", 0)))
        sampled.extend(chosen)

    sampled.sort(key=lambda x: int(x.get("line_no", 0)))
    return sampled


def _build_query_rows(
    *, test_rows: List[tuple[int, dict]], config: RetrievalConfig, sampling_seed: int = 42
) -> List[Dict]:
    queries: List[Dict] = []
    for line_no, entry in test_rows:
        tag = get_str(entry, "tag") or "UNKNOWN"
        if tag == "UNKNOWN":
            continue

        retrieval_ctx = build_input_text(entry, mode=config.query_context_mode)
        if not retrieval_ctx:
            continue

        target_ctx = build_input_text(entry, mode=config.target_context_mode)
        if not target_ctx:
            continue

        queries.append(
            {
                "line_no": int(line_no),
                "entry": entry,
                "tag": tag,
                "retrieval_ctx": retrieval_ctx,
                "target_ctx": target_ctx,
                "gold_c": get_str(entry, "commentary"),
                "gold_r": get_str(entry, "refined_commentary"),
                "q_match": get_match_id(entry),
                "q_seg": get_seg_index(entry),
            }
        )

    if not queries:
        return []

    sampled = _sample_queries_by_ratio(
        queries, ratio=getattr(config, "test_sample_ratio", 1.0), seed=sampling_seed
    )
    if len(sampled) != len(queries):
        logger.info(
            "Applied test_sample_ratio=%.3f | eligible_queries=%d -> sampled_queries=%d",
            float(getattr(config, "test_sample_ratio", 1.0)),
            len(queries),
            len(sampled),
        )

    if config.max_test > 0:
        sampled = sampled[: int(config.max_test)]

    return sampled


def build_zeroshot_dump(
    *, test_rows: List[tuple[int, dict]], config: RetrievalConfig, sampling_seed: int = 42
) -> List[Dict]:
    queries = _build_query_rows(test_rows=test_rows, config=config, sampling_seed=sampling_seed)
    dump_rows: List[Dict] = []
    for q in queries:
        dump_rows.append(
            {
                "test_line": int(q["line_no"]),
                "tag": q["tag"],
                "index_context_mode": config.index_context_mode,
                "query_context_mode": config.query_context_mode,
                "example_context_mode": config.example_context_mode,
                "target_context_mode": config.target_context_mode,
                "retrieval_mode": "none",
                "query_match_id": q["q_match"],
                "query_seg_index": q["q_seg"],
                "retrieval_query_text": "",
                "query_text": q["target_ctx"],
                "gold_commentary": q["gold_c"],
                "gold_refined_commentary": q["gold_r"],
                "retrieved": [],
            }
        )
    logger.info("Built ZEROSHOT dump for %d test queries", len(dump_rows))
    return dump_rows


def _retrieve_semantic(
    queries, config: RetrievalConfig, collection, batch_size: int, embedder
) -> Dict[int, List[Dict]]:
    results_by_idx: Dict[int, List[Dict]] = {}

    def _process_batch(batch_idxs: List[int], res: Dict):
        ids_list = res.get("ids", [])
        docs_list = res.get("documents", [])
        mds_list = res.get("metadatas", [])
        dists_list = res.get("distances", [])

        for local_i, qi in enumerate(batch_idxs):
            q = queries[qi]
            q_match = q["q_match"]

            ids = ids_list[local_i] if local_i < len(ids_list) else []
            docs = docs_list[local_i] if local_i < len(docs_list) else []
            mds = mds_list[local_i] if local_i < len(mds_list) else []
            dists = dists_list[local_i] if local_i < len(dists_list) else []

            retrieved: List[Dict] = []
            for _id, doc, md, distv in zip(ids, docs, mds, dists):
                md = md or {}
                cand_match = get_match_id(md)

                if config.exclude_same_match and q_match and cand_match and (q_match == cand_match):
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
                        "distance": float(distv) if distv is not None else None,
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
            logger.info("Retrieval (filter_same_tag=ON) tag=%s queries=%d", tag, len(idxs))
            for batch_idxs in tqdm(
                list(iter_chunks(idxs, batch_size)), desc=f"Query[{tag}]", unit="batch"
            ):
                texts = [queries[qi]["retrieval_ctx"] for qi in batch_idxs]
                q_embs = embedder.embed_texts_as_list(texts)
                res = collection.query(
                    query_embeddings=q_embs,
                    n_results=config.top_k + config.overfetch,
                    where={"tag": tag},
                    include=["documents", "metadatas", "distances"],
                )
                _process_batch(batch_idxs, res)

    else:
        all_idxs = list(range(len(queries)))
        for batch_idxs in tqdm(
            list(iter_chunks(all_idxs, batch_size)), desc="Query[ALL]", unit="batch"
        ):
            texts = [queries[qi]["retrieval_ctx"] for qi in batch_idxs]
            q_embs = embedder.embed_texts_as_list(texts)
            res = collection.query(
                query_embeddings=q_embs,
                n_results=config.top_k + config.overfetch,
                where=None,
                include=["documents", "metadatas", "distances"],
            )
            _process_batch(batch_idxs, res)

    return results_by_idx


def build_retrieval_dump(
    *,
    test_rows: List[tuple[int, dict]],
    embedder,
    collection,
    config: RetrievalConfig,
    corpus_index: Optional[CorpusIndex] = None,
    bm25_index: Optional[BM25Index] = None,
    sampling_seed: int = 42,
) -> List[Dict]:
    mode = config.mode

    queries = _build_query_rows(test_rows=test_rows, config=config, sampling_seed=sampling_seed)
    if not queries:
        logger.info("No eligible test queries after filtering.")
        return []

    batch_size = int(getattr(embedder, "batch_size_hint", 32) or 32) if embedder is not None else 64
    batch_size = max(1, min(batch_size, 256))

    if mode == "random":
        results_by_idx = retrieve_random(queries, config, collection, batch_size, corpus_index)
    elif mode == "bm25":
        results_by_idx = retrieve_bm25(queries, config, collection, batch_size, bm25_index)
    else:
        results_by_idx = _retrieve_semantic(queries, config, collection, batch_size, embedder)

    dump_rows: List[Dict] = []
    for i, q in enumerate(queries):
        dump_rows.append(
            {
                "test_line": int(q["line_no"]),
                "tag": q["tag"],
                "index_context_mode": config.index_context_mode,
                "query_context_mode": config.query_context_mode,
                "example_context_mode": config.example_context_mode,
                "target_context_mode": config.target_context_mode,
                "retrieval_mode": mode,
                "query_match_id": q["q_match"],
                "query_seg_index": q["q_seg"],
                "retrieval_query_text": q["retrieval_ctx"],
                "query_text": q["target_ctx"],
                "gold_commentary": q["gold_c"],
                "gold_refined_commentary": q["gold_r"],
                "retrieved": results_by_idx.get(i, []),
            }
        )

    logger.info("Built retrieval dump for %d test queries", len(dump_rows))
    return dump_rows
