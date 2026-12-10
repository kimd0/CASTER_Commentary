"""Share a retrieval index across experiments with compatible inputs."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from tqdm import tqdm

from caster_commentary.data.records import iter_jsonl, write_json
from caster_commentary.retrieval.bm25 import build_bm25_index
from caster_commentary.retrieval.chroma_index import TempChromaStore
from caster_commentary.retrieval.embeddings import create_embedder_from_run_config
from caster_commentary.retrieval.index_segments import ingest_splits_to_collection
from caster_commentary.retrieval.random_sampling import build_corpus_index

from .config_loader import load_experiments_from_yaml
from .run_experiment import ExampleIndex, run_generation_experiment
from .run_output import ensure_dir, slugify, timestamp
from .settings import RunConfig


def _index_settings(config: RunConfig) -> tuple:
    """Identify runs that can reuse the same index and loaded queries."""
    return (
        config.embed_backend,
        config.embed_checkpoint,
        config.embed_pooling,
        config.test_file,
        config.embed_batch_size,
        config.train_file,
        config.valid_file or "",
        config.retrieval.index_context_mode,
        config.embed_max_length,
        config.device,
        config.trust_remote_code,
        config.use_fast_tokenizer,
        config.torch_dtype,
        config.attn_implementation or "",
        config.embed_api_base_url,
        config.embedding_key_env,
        config.embedding_key_file,
        config.embed_timeout_seconds,
        config.embed_max_retries,
        config.embed_max_workers,
        tuple(config.embed_provider_only or []),
    )


def run_suite(config_path: str, experiment: str | None = None) -> None:
    suite_meta, run_configs = load_experiments_from_yaml(config_path)

    if experiment is not None:
        run_configs = [config for config in run_configs if config.experiment_name == experiment]
        if not run_configs:
            raise ValueError(f"No experiment named {experiment!r} in {config_path}")

    group_runs = suite_meta.get("group_runs", True)
    suite_name = str(suite_meta.get("name") or "suite").strip()
    suite_dir = None
    if group_runs:
        base_out = Path(run_configs[0].output_dir)
        suite_dir = ensure_dir(
            base_out / f"{timestamp()}__suite__{slugify(suite_name)}_{uuid4().hex[:8]}"
        )
        run_configs = [replace(config, output_dir=str(suite_dir)) for config in run_configs]
    else:
        suite_dir = Path(run_configs[0].output_dir)

    run_summaries = []
    groups = defaultdict(list)
    for config in run_configs:
        if config.generation.prompt_mode == "zeroshot":
            summary = run_generation_experiment(
                config, list(iter_jsonl(config.test_file)), ExampleIndex()
            )
            run_summaries.append(
                {
                    "experiment_name": config.experiment_name,
                    "prompt_mode": "zeroshot",
                    "run_dir": summary["run_dir"],
                    "shared_db": None,
                    "embed_checkpoint": config.embed_checkpoint,
                    "generation_backend": config.generation.backend,
                    "generation_model": config.generation.model_name_or_path,
                    "eval_mode": config.eval_mode,
                }
            )
        else:
            groups[_index_settings(config)].append(config)

    for experiments in groups.values():
        run_summaries.extend(run_indexed_experiments(experiments))

    suite_summary = {
        "config_path": str(config_path),
        "suite": suite_meta,
        "n_experiments": len(run_summaries),
        "experiments": run_summaries,
    }

    write_json(Path(suite_dir) / "suite_summary.json", suite_summary)
    print(json.dumps(suite_summary, ensure_ascii=False, indent=2))


def run_indexed_experiments(experiments):
    run_summaries = []
    index_config = experiments[0]
    keep_db = any(c.keep_temp_db for c in experiments)

    collection_name = f"suite_{slugify(index_config.embed_checkpoint)}_{uuid4().hex[:8]}"
    test_rows = list(iter_jsonl(index_config.test_file))

    with TempChromaStore(keep_db=keep_db) as store:
        collection = store.get_collection(collection_name)

        splits = [("train", index_config.train_file)]
        if index_config.valid_file:
            splits.append(("valid", index_config.valid_file))

        counts = ingest_splits_to_collection(
            collection=collection,
            embed_backend=index_config.embed_backend,
            checkpoint_dir=index_config.embed_checkpoint,
            splits=splits,
            context_mode=index_config.retrieval.index_context_mode,
            batch_size=index_config.embed_batch_size,
            max_length=index_config.embed_max_length,
            pooling=index_config.embed_pooling,
            device=index_config.device,
            trust_remote_code=index_config.trust_remote_code,
            use_fast_tokenizer=index_config.use_fast_tokenizer,
            torch_dtype=index_config.torch_dtype,
            attn_implementation=index_config.attn_implementation,
            embed_api_base_url=index_config.embed_api_base_url,
            embed_api_keys_env=index_config.embedding_key_env,
            embed_api_keys_file=index_config.embedding_key_file,
            embed_provider_only=index_config.embed_provider_only,
            embed_timeout_seconds=index_config.embed_timeout_seconds,
            embed_max_retries=index_config.embed_max_retries,
            embed_max_workers=index_config.embed_max_workers,
            multi_gpu=None,
        )

        embedder = create_embedder_from_run_config(index_config)

        retrieval_modes = {run.retrieval.mode for run in experiments}

        corpus_index = None
        if "random" in retrieval_modes:
            corpus_index = build_corpus_index(
                splits=splits, context_mode=index_config.retrieval.index_context_mode
            )

        bm25_index = None
        if "bm25" in retrieval_modes:
            bm25_index = build_bm25_index(
                splits=splits, context_mode=index_config.retrieval.index_context_mode
            )

        db_count = collection.count()

        index = ExampleIndex(
            collection=collection,
            embedder=embedder,
            corpus_index=corpus_index,
            bm25_index=bm25_index,
            name=collection_name,
            directory=store.db_root,
            train_count=counts.train_added,
            valid_count=counts.valid_added,
            count=db_count,
        )

        for config in tqdm(experiments, desc="Experiments", unit="exp", leave=False):
            summary = run_generation_experiment(config, test_rows, index)
            run_summaries.append(
                {
                    "experiment_name": config.experiment_name,
                    "prompt_mode": config.generation.prompt_mode,
                    "run_dir": summary.get("run_dir"),
                    "embed_checkpoint": config.embed_checkpoint,
                    "generation_backend": config.generation.backend,
                    "generation_model": config.generation.model_name_or_path,
                    "eval_mode": config.eval_mode,
                    "shared_db": {
                        "temp_db_path": store.db_root,
                        "collection_name": collection_name,
                        "db_total": db_count,
                        "train_added": counts.train_added,
                        "valid_added": counts.valid_added,
                    },
                }
            )

        del embedder

    return run_summaries
