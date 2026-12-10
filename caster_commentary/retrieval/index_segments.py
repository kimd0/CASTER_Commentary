"""Embed prepared training and validation cases and populate the retrieval index."""
from __future__ import annotations

import logging
import os
import queue
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from tqdm import tqdm

from caster_commentary.data.records import iter_jsonl
from caster_commentary.data.segment_context import build_input_text, make_id, make_metadata
from caster_commentary.model_runtime import resolve_device

logger = logging.getLogger(__name__)


@dataclass
class IngestCounts:
    train_added: int = 0
    valid_added: int = 0

    def total(self) -> int:
        return int(self.train_added) + int(self.valid_added)


def _embed_resilient(embedder, texts: List[str]) -> torch.Tensor:
    """Embed with a simple OOM fallback by splitting the batch."""

    try:
        return embedder.embed_texts(texts)
    except RuntimeError as e:
        msg = str(e).lower()
        if "out of memory" not in msg or len(texts) <= 1:
            raise

    try:
        torch.cuda.empty_cache()
    except Exception:
        pass

    mid = max(1, len(texts) // 2)
    left = _embed_resilient(embedder, texts[:mid])
    right = _embed_resilient(embedder, texts[mid:])
    return torch.cat([left, right], dim=0)


def _embed_worker_main(
    *,
    worker_id: int,
    device_id: int,
    checkpoint_dir: str,
    max_length: int,
    pooling: str,
    trust_remote_code: bool,
    use_fast_tokenizer: bool,
    torch_dtype: str,
    attn_implementation: Optional[str],
    task_q,
    result_q,
) -> None:
    """One process pinned to one CUDA device.

    Receives tasks of (batch_id, texts) and returns (batch_id, embeddings_np, error_str).
    """

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if torch.cuda.is_available():
        torch.cuda.set_device(device_id)

    from .embeddings import EmbeddingModel

    embedder = EmbeddingModel(
        checkpoint_dir,
        device=f"cuda:{device_id}" if torch.cuda.is_available() else "cpu",
        max_length=max_length,
        pooling=pooling,
        trust_remote_code=trust_remote_code,
        use_fast_tokenizer=use_fast_tokenizer,
        torch_dtype=torch_dtype,
        attn_implementation=attn_implementation,
    )

    logger.info("[embed-worker-%d] ready on cuda:%d", worker_id, device_id)

    while True:
        task = task_q.get()
        if task is None:
            break

        batch_id, texts = task
        try:
            emb = _embed_resilient(embedder, texts)
            result_q.put((batch_id, emb.numpy(), None))
        except Exception as e:
            result_q.put((batch_id, None, repr(e)))


def _supports_multi_gpu(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_available() and torch.cuda.device_count() >= 2


def _insert_embeddings(
    *,
    collection,
    ids: List[str],
    embeddings,
    documents: List[str],
    metadatas: List[Dict[str, Any]],
) -> None:
    collection.add(
        ids=ids,
        embeddings=embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings,
        documents=documents,
        metadatas=metadatas,
    )


def segment_batches(split, path, *, context_mode, batch_size):
    ids, texts, metadata = [], [], []
    for line_no, record in tqdm(iter_jsonl(path), desc=f"Index {split}", unit="segments"):
        if record.get("tag", "UNKNOWN") == "UNKNOWN":
            continue
        text = build_input_text(record, mode=context_mode)
        if not text:
            continue
        ids.append(make_id(split, record, line_no))
        texts.append(text)
        metadata.append(make_metadata(split, record, path, line_no))
        if len(ids) == batch_size:
            yield ids, texts, metadata
            ids, texts, metadata = [], [], []
    if ids:
        yield ids, texts, metadata


def ingest_splits_to_collection(
    *,
    collection,
    embed_backend: str,
    checkpoint_dir: str,
    splits: Sequence[Tuple[str, str]],
    context_mode: str,
    batch_size: int,
    max_length: int,
    pooling: str = "auto",
    device: str = "auto",
    trust_remote_code: bool = True,
    use_fast_tokenizer: bool = True,
    torch_dtype: str = "bfloat16",
    attn_implementation: Optional[str] = "flash_attention_2",
    embed_api_base_url: str = "https://openrouter.ai/api/v1/embeddings",
    embed_api_keys_env: str = "OPENROUTER_API_KEYS",
    embed_api_keys_file: Optional[str] = None,
    embed_provider_only: Optional[List[str]] = None,
    embed_timeout_seconds: int = 60,
    embed_max_retries: int = 3,
    embed_max_workers: Optional[int] = None,
    multi_gpu: Optional[bool] = None,
    max_inflight_batches: Optional[int] = None,
) -> IngestCounts:
    """Ingest train/valid splits into a Chroma collection."""

    backend = (embed_backend or "local_hf").strip().lower()

    if backend != "local_hf":
        multi_gpu = False

    dev = resolve_device(device)
    if multi_gpu is None:
        multi_gpu = _supports_multi_gpu(dev)

    if backend in {"openrouter", "or"}:
        from .embeddings import OpenRouterEmbeddingConfig, OpenRouterEmbeddingModel

        embedder = OpenRouterEmbeddingModel(
            OpenRouterEmbeddingConfig(
                model=str(checkpoint_dir),
                api_base_url=str(embed_api_base_url),
                api_keys_env=str(embed_api_keys_env),
                api_keys_file=embed_api_keys_file,
                provider_only=embed_provider_only,
                timeout_seconds=int(embed_timeout_seconds),
                max_retries=int(embed_max_retries),
                max_workers=embed_max_workers,
            )
        )

        return _index_remote(
            collection, splits, context_mode, batch_size, embedder, max_inflight_batches
        )
    if not multi_gpu:
        from .embeddings import EmbeddingModel

        embedder = EmbeddingModel(
            checkpoint_dir,
            device=device,
            max_length=max_length,
            pooling=pooling,
            trust_remote_code=trust_remote_code,
            use_fast_tokenizer=use_fast_tokenizer,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
        )

        return _index_local(collection, splits, context_mode, batch_size, embedder)
    return _index_multi_gpu(
        collection,
        splits,
        context_mode,
        batch_size,
        checkpoint_dir,
        max_length,
        pooling,
        trust_remote_code,
        use_fast_tokenizer,
        torch_dtype,
        attn_implementation,
        max_inflight_batches,
    )


def _index_local(collection, splits, context_mode, batch_size, embedder):
    counts = IngestCounts()
    for split, path in splits:
        for ids, texts, metadata in segment_batches(
            split, path, context_mode=context_mode, batch_size=batch_size
        ):
            _insert_embeddings(
                collection=collection,
                ids=ids,
                documents=texts,
                metadatas=metadata,
                embeddings=embedder.embed_texts(texts).numpy(),
            )
            if split == "train":
                counts.train_added += len(ids)
            else:
                counts.valid_added += len(ids)
    return counts


def _index_remote(collection, splits, context_mode, batch_size, embedder, max_inflight_batches):
    counts = IngestCounts()
    max_workers_eff = int(embedder.max_workers)
    if max_inflight_batches is None:
        max_inflight_batches = max(8, 4 * max_workers_eff)

    logger.info(
        "Indexing remote embeddings | workers=%d | batch_size=%d | inflight=%d",
        max_workers_eff,
        batch_size,
        max_inflight_batches,
    )

    futures = set()
    fut_cache: Dict[Any, Tuple[str, List[str], List[str], List[Dict[str, Any]]]] = {}

    def _submit(
        split_name: str,
        ids: List[str],
        texts: List[str],
        docs: List[str],
        mds: List[Dict[str, Any]],
    ):
        fut = executor.submit(embedder.embed_texts_as_list, list(texts))
        fut_cache[fut] = (split_name, ids, docs, mds)
        futures.add(fut)

    def _drain_one():
        nonlocal futures
        done, _ = wait(futures, return_when=FIRST_COMPLETED)
        if not done:
            return
        fut = next(iter(done))
        futures.remove(fut)
        split_name, ids, docs, mds = fut_cache.pop(fut)
        embs = fut.result()
        _insert_embeddings(
            collection=collection, ids=ids, embeddings=embs, documents=docs, metadatas=mds
        )
        if split_name == "train":
            counts.train_added += len(ids)
        elif split_name == "valid":
            counts.valid_added += len(ids)

    with ThreadPoolExecutor(max_workers=max_workers_eff) as executor:
        for split_name, file_path in splits:
            for ids, texts, metadata in segment_batches(
                split_name, file_path, context_mode=context_mode, batch_size=batch_size
            ):
                _submit(split_name, ids, texts, texts, metadata)
                while len(futures) >= max_inflight_batches:
                    _drain_one()

        while futures:
            _drain_one()

    return counts


def _index_multi_gpu(
    collection,
    splits,
    context_mode,
    batch_size,
    checkpoint_dir,
    max_length,
    pooling,
    trust_remote_code,
    use_fast_tokenizer,
    torch_dtype,
    attn_implementation,
    max_inflight_batches,
):
    counts = IngestCounts()
    import multiprocessing as mp

    n_gpus = torch.cuda.device_count()
    gpu_ids = list(range(n_gpus))

    if max_inflight_batches is None:
        max_inflight_batches = max(4, 4 * len(gpu_ids))

    logger.info(
        "Using multi-GPU embedding for ingestion | gpus=%s | batch_size=%d", gpu_ids, batch_size
    )

    ctx = mp.get_context("spawn")
    task_q = ctx.Queue(maxsize=max_inflight_batches)
    result_q = ctx.Queue(maxsize=max_inflight_batches)

    workers: List[mp.Process] = []
    for wi, gid in enumerate(gpu_ids):
        p = ctx.Process(
            target=_embed_worker_main,
            kwargs={
                "worker_id": wi,
                "device_id": gid,
                "checkpoint_dir": checkpoint_dir,
                "max_length": max_length,
                "pooling": pooling,
                "trust_remote_code": trust_remote_code,
                "use_fast_tokenizer": use_fast_tokenizer,
                "torch_dtype": torch_dtype,
                "attn_implementation": attn_implementation,
                "task_q": task_q,
                "result_q": result_q,
            },
            daemon=True,
        )
        p.start()
        workers.append(p)

    batch_cache: Dict[int, Tuple[str, List[str], List[str], List[Dict[str, Any]]]] = {}
    next_batch_id = 0
    inflight = 0

    def _drain_one() -> None:
        nonlocal inflight
        try:
            batch_id, emb_np, err = result_q.get(timeout=120)
        except queue.Empty:
            raise RuntimeError("Timed out waiting for embedding worker results.")

        if batch_id not in batch_cache:
            raise RuntimeError(f"Internal error: missing batch_id in cache: {batch_id}")

        split_name, ids, docs, mds = batch_cache.pop(batch_id)

        if err is not None:
            raise RuntimeError(f"Embedding worker failed for batch_id={batch_id}: {err}")
        if emb_np is None:
            raise RuntimeError(f"Embedding worker returned no embeddings for batch_id={batch_id}")

        _insert_embeddings(
            collection=collection, ids=ids, embeddings=emb_np, documents=docs, metadatas=mds
        )
        if split_name == "train":
            counts.train_added += len(ids)
        elif split_name == "valid":
            counts.valid_added += len(ids)

        inflight = max(0, inflight - 1)

    def _submit_batch(
        split_name: str,
        ids: List[str],
        texts: List[str],
        docs: List[str],
        mds: List[Dict[str, Any]],
    ) -> None:
        nonlocal next_batch_id, inflight
        batch_id = next_batch_id
        next_batch_id += 1
        batch_cache[batch_id] = (split_name, ids, docs, mds)
        task_q.put((batch_id, texts))
        inflight += 1

    try:
        for split_name, file_path in splits:
            for ids, texts, metadata in segment_batches(
                split_name, file_path, context_mode=context_mode, batch_size=batch_size
            ):
                _submit_batch(split_name, ids, texts, texts, metadata)
                while inflight >= max_inflight_batches:
                    _drain_one()

            while inflight > 0:
                _drain_one()

        return counts
    finally:
        # A failed worker may leave a full input queue. Shutdown must not block on a sentinel.
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
        for worker in workers:
            worker.join()
        for channel in (task_q, result_q):
            channel.cancel_join_thread()
            channel.close()
