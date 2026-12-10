"""Generate and score commentary for each tag-filter variant of one experiment."""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from caster_commentary.data.records import write_json, write_jsonl
from caster_commentary.evaluation.metrics import evaluate_generation_rows, evaluate_retrieval_dump
from caster_commentary.evaluation.reports import compare_tag_filters, summarize_generation_integrity
from caster_commentary.generation.backends import BaseGenerator, GenerationRequest, create_generator
from caster_commentary.generation.prompts import build_prompt_bundle, prepare_icl_examples
from caster_commentary.model_runtime import set_seed
from caster_commentary.retrieval.bm25 import BM25Index
from caster_commentary.retrieval.embeddings import BaseEmbedder
from caster_commentary.retrieval.example_search import build_retrieval_dump, build_zeroshot_dump
from caster_commentary.retrieval.random_sampling import CorpusIndex

from .run_output import ensure_dir, slugify, timestamp
from .settings import RetrievalConfig, RunConfig

logger = logging.getLogger(__name__)


def _make_run_dir(config: RunConfig) -> Path:
    name = slugify(config.experiment_name or "experiment")
    directory = Path(config.output_dir) / f"{name}__{timestamp()}_{uuid4().hex[:8]}"
    return ensure_dir(directory)


def _run_generation(
    dump_rows: List[Dict[str, Any]],
    config: RunConfig,
    generator: BaseGenerator,
    *,
    filter_same_tag: Optional[bool],
) -> List[Dict[str, Any]]:
    requests: List[GenerationRequest] = []

    prompt_mode = (config.generation.prompt_mode or "icl").strip().lower()
    if prompt_mode in {"zero-shot", "zero_shot", "zero"}:
        prompt_mode = "zeroshot"
    if prompt_mode not in {"icl", "zeroshot"}:
        raise ValueError(f"Unsupported prompt_mode: {config.generation.prompt_mode}")

    for row in dump_rows:
        prompt_examples = []
        if prompt_mode == "icl":
            prompt_examples = prepare_icl_examples(
                row["tag"],
                row.get("retrieved", []),
                filter_same_tag=bool(filter_same_tag),
                max_examples=int(config.retrieval.top_k),
            )

        bundle = build_prompt_bundle(
            prompt_mode=prompt_mode,
            tag=row["tag"],
            query_text=row["query_text"],
            retrieved=prompt_examples,
            filter_same_tag=filter_same_tag,
        )
        assert (
            bundle.system_prompt and bundle.system_prompt.strip()
        ), f"Empty system prompt for test:{row['test_line']}"

        row["prompt"] = bundle.debug_prompt or bundle.user_prompt
        row["system_prompt"] = bundle.system_prompt
        row["prompt_mode"] = prompt_mode
        row["prompt_template_name"] = bundle.template_name
        row["prompt_examples"] = bundle.prompt_examples or prompt_examples
        row["prompt_examples_count"] = len(bundle.prompt_examples or prompt_examples)
        requests.append(
            GenerationRequest(
                request_id=f"test:{row['test_line']}",
                user_prompt=bundle.user_prompt,
                metadata={"tag": row["tag"]},
                system_prompt=bundle.system_prompt,
                messages=bundle.messages,
            )
        )

    responses = generator.generate_many(requests)
    response_map = {resp.request_id: resp for resp in responses}

    out_rows: List[Dict[str, Any]] = []
    for row in dump_rows:
        req_id = f"test:{row['test_line']}"
        resp = response_map.get(req_id)
        out = dict(row)
        if resp is None:
            out.update(
                {
                    "generated_commentary": "",
                    "raw_generation": "",
                    "generation_backend": config.generation.backend,
                    "generation_model": config.generation.model_name_or_path,
                    "latency_seconds": None,
                    "generation_usage": None,
                    "generation_error": "missing response",
                    "generation_finish_reason": None,
                    "generation_native_finish_reason": None,
                }
            )
        else:
            out.update(
                {
                    "generated_commentary": resp.text,
                    "raw_generation": resp.raw_text,
                    "generation_backend": resp.backend,
                    "generation_model": resp.model_name,
                    "latency_seconds": resp.latency_seconds,
                    "generation_usage": resp.usage,
                    "generation_error": resp.error,
                    "generation_finish_reason": resp.finish_reason,
                    "generation_native_finish_reason": resp.native_finish_reason,
                }
            )
        out_rows.append(out)

    return out_rows


@dataclass
class ExampleIndex:
    collection: Any = None
    embedder: Optional[BaseEmbedder] = None
    corpus_index: Optional[CorpusIndex] = None
    bm25_index: Optional[BM25Index] = None
    name: Optional[str] = None
    directory: Optional[str] = None
    train_count: int = 0
    valid_count: int = 0
    count: int = 0


def _run_variant(config, test_rows, index, generator, variant_dir, filter_same_tag):
    variant_name = variant_dir.name
    prompt_mode = config.generation.prompt_mode
    retrieval_dump_path = variant_dir / "retrieval_dump.jsonl"
    retrieval_eval_path = variant_dir / "retrieval_eval_summary.json"
    generation_results_path = variant_dir / "generation_results.jsonl"
    generation_scored_path = variant_dir / "generation_results_scored.jsonl"
    generation_eval_path = variant_dir / "generation_eval_summary.json"
    variant_summary_path = variant_dir / "run_summary.json"
    variant_config_path = variant_dir / "resolved_config_variant.json"

    variant_config_dict = config.to_dict()
    variant_config_dict["retrieval"]["filter_same_tag"] = filter_same_tag
    write_json(variant_config_path, variant_config_dict)

    retrieval_cfg: RetrievalConfig = replace(
        config.retrieval,
        filter_same_tag=(bool(filter_same_tag) if filter_same_tag is not None else False),
    )

    if prompt_mode == "zeroshot":
        retrieval_dump = build_zeroshot_dump(
            test_rows=test_rows,
            config=retrieval_cfg,
            sampling_seed=config.seed,
        )
    else:
        retrieval_dump = build_retrieval_dump(
            test_rows=test_rows,
            embedder=index.embedder,
            collection=index.collection,
            config=retrieval_cfg,
            corpus_index=index.corpus_index,
            bm25_index=index.bm25_index,
            sampling_seed=config.seed,
        )
    write_jsonl(retrieval_dump_path, retrieval_dump)

    generation_rows = None
    generation_summary = None
    generation_integrity = None
    if config.eval_mode in {"generation", "both"}:
        if generator is None:
            raise RuntimeError("generator is None but eval_mode requires generation")

        generation_rows = _run_generation(
            retrieval_dump, config, generator, filter_same_tag=filter_same_tag
        )
        write_jsonl(generation_results_path, generation_rows)
        generation_integrity = summarize_generation_integrity(generation_rows, config)
        invalid = generation_integrity["counts"]["invalid_final_generation"]
        if invalid:
            logger.warning("%s has %d invalid generated lines", variant_name, invalid)

        generation_summary, generation_scored_rows = evaluate_generation_rows(
            generation_rows, config.eval_config
        )
        write_jsonl(generation_scored_path, generation_scored_rows)
        write_json(generation_eval_path, generation_summary)

    retrieval_summary = None
    if prompt_mode != "zeroshot" and config.eval_mode in {"retrieval", "both"}:
        retrieval_summary = evaluate_retrieval_dump(retrieval_dump, config.eval_config)
        write_json(retrieval_eval_path, retrieval_summary)

    variant_summary = {
        "variant": variant_name,
        "filter_same_tag": filter_same_tag,
        "variant_dir": str(variant_dir),
        "embed_checkpoint": config.embed_checkpoint,
        "generation_backend": config.generation.backend,
        "generation_model": config.generation.model_name_or_path,
        "prompt_mode": (config.generation.prompt_mode or "icl"),
        "eval_mode": config.eval_mode,
        "collection_name": index.name,
        "temp_db_path": index.directory,
        "keep_temp_db": config.keep_temp_db,
        "counts": {
            "train_added": index.train_count,
            "valid_added": index.valid_count,
            "db_total": index.count,
            "retrieval_queries": len(retrieval_dump),
            "generation_queries": len(generation_rows) if generation_rows is not None else 0,
        },
        "paths": {
            "resolved_config_variant": str(variant_config_path),
            "retrieval_dump": str(retrieval_dump_path),
            "retrieval_eval": str(retrieval_eval_path) if retrieval_summary is not None else None,
            "generation_results": str(generation_results_path)
            if generation_rows is not None
            else None,
            "generation_scored": str(generation_scored_path)
            if generation_rows is not None
            else None,
            "generation_eval": str(generation_eval_path)
            if generation_summary is not None
            else None,
        },
        "generation_integrity": generation_integrity,
        "retrieval_eval_summary": retrieval_summary,
        "generation_eval_summary": generation_summary,
    }

    write_json(variant_summary_path, variant_summary)
    return variant_summary


def _write_run_summary(config, index, run_dir, variant_results):
    resolved_config_path = run_dir / "resolved_config.json"
    compare_summary_path = run_dir / "compare_summary.json"
    parent_summary_path = run_dir / "run_summary.json"
    on = variant_results.get("filter_same_tag_on")
    off = variant_results.get("filter_same_tag_off")

    delta = None
    if on is not None and off is not None:
        delta = compare_tag_filters(
            on_retrieval=on.get("retrieval_eval_summary"),
            off_retrieval=off.get("retrieval_eval_summary"),
            on_generation=on.get("generation_eval_summary"),
            off_generation=off.get("generation_eval_summary"),
        )
    compare = {
        "run_dir": str(run_dir),
        "embed_checkpoint": config.embed_checkpoint,
        "prompt_mode": config.generation.prompt_mode,
        "eval_mode": config.eval_mode,
        "variants": {
            name: {"variant_dir": row["variant_dir"], "paths": row["paths"]}
            for name, row in variant_results.items()
        },
        "delta_on_minus_off": delta,
    }
    if "zeroshot" in variant_results:
        compare[
            "not_applicable"
        ] = "zeroshot does not use retrieval examples, so filter_same_tag ON/OFF comparison is skipped."
    write_json(compare_summary_path, compare)

    parent_summary = {
        "run_dir": str(run_dir),
        "embed_checkpoint": config.embed_checkpoint,
        "generation_backend": config.generation.backend,
        "generation_model": config.generation.model_name_or_path,
        "prompt_mode": (config.generation.prompt_mode or "icl"),
        "eval_mode": config.eval_mode,
        "collection_name": index.name,
        "temp_db_path": index.directory,
        "keep_temp_db": config.keep_temp_db,
        "paths": {
            "resolved_config": str(resolved_config_path),
            "compare_summary": str(compare_summary_path),
            "filter_same_tag_on": (on or {}).get("variant_dir"),
            "filter_same_tag_off": (off or {}).get("variant_dir"),
            "zeroshot": (variant_results.get("zeroshot") or {}).get("variant_dir"),
        },
        "variants": variant_results,
        "delta_on_minus_off": delta,
    }
    write_json(parent_summary_path, parent_summary)

    return parent_summary


def run_generation_experiment(config: RunConfig, test_rows, index: ExampleIndex):
    set_seed(config.seed)
    run_dir = _make_run_dir(config)
    write_json(run_dir / "resolved_config.json", config.to_dict())
    generator = (
        create_generator(config.generation) if config.eval_mode in {"generation", "both"} else None
    )
    if config.generation.prompt_mode == "zeroshot":
        variants = [("zeroshot", None)]
    else:
        variants = [("filter_same_tag_on", True), ("filter_same_tag_off", False)]
    results = {}
    for name, filter_same_tag in variants:
        results[name] = _run_variant(
            config, test_rows, index, generator, ensure_dir(run_dir / name), filter_same_tag
        )
    return _write_run_summary(config, index, run_dir, results)
