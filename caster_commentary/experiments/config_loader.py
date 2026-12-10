"""Resolve shared defaults, suite settings and named experiment overrides."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml

from .settings import EvalConfig, GenerationConfig, RetrievalConfig, RunConfig


def _mapping(value: object, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping.")
    return value


def _read_yaml(path: Path) -> dict:
    return _mapping(yaml.safe_load(path.read_text(encoding="utf-8")), str(path))


def _merge(defaults: dict, overrides: dict) -> dict:
    merged = defaults.copy()
    for key, value in overrides.items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _normalize_layer(settings: dict) -> dict:
    """Resolve aliases before merging so an override always wins across layers."""
    options = settings.copy()
    embedding = _mapping(options.pop("embedding", {}), "embedding").copy()
    if "model" in embedding and "checkpoint" in embedding:
        raise ValueError("Specify only one of embedding.model and embedding.checkpoint.")
    for key, value in embedding.items():
        if key in {"model", "checkpoint"}:
            field = "embed_checkpoint"
        elif key in {
            "device",
            "trust_remote_code",
            "use_fast_tokenizer",
            "torch_dtype",
            "attn_implementation",
        }:
            field = key
        else:
            field = f"embed_{key}"
        options.setdefault(field, value)

    generation = _mapping(options.get("generation", {}), "generation").copy()
    if "model" in generation:
        generation["model_name_or_path"] = generation.pop("model")
    if "provider" in generation:
        provider = _mapping(generation.pop("provider"), "generation.provider")
        if provider.keys() != {"order"}:
            raise ValueError("generation.provider expects an order list.")
        generation["provider_order"] = provider["order"]
    options["generation"] = generation

    retrieval = _mapping(options.get("retrieval", {}), "retrieval").copy()
    if "context_mode" in retrieval:
        context = retrieval.pop("context_mode")
        for key in ("index_context_mode", "query_context_mode", "example_context_mode"):
            retrieval.setdefault(key, context)
        retrieval.setdefault("target_context_mode", retrieval["query_context_mode"])
    options["retrieval"] = retrieval

    evaluation = _mapping(options.get("eval_config", {}), "eval_config").copy()
    bertscore = _mapping(evaluation.pop("bertscore", {}), "eval_config.bertscore")
    evaluation.update({f"bertscore_{key}": value for key, value in bertscore.items()})
    options["eval_config"] = evaluation
    return options


def _build_run(settings: dict, name: str) -> RunConfig:
    options = deepcopy(settings)
    evaluation = EvalConfig(**options.pop("eval_config"))
    generation = options.pop("generation").copy()
    generation.setdefault("backend", "openrouter")
    mode = options.get("eval_mode", "generation")
    if mode not in {"generation", "retrieval", "both", "none"}:
        raise ValueError(f"Unknown evaluation mode {mode!r}.")
    if mode in {"none", "retrieval"}:
        generation.setdefault("model_name_or_path", "retrieval-only")

    retrieval = options.pop("retrieval").copy()
    retrieval.setdefault("target_context_mode", retrieval.get("query_context_mode", "train_input"))
    retrieval.setdefault("answer_key_priority", ["commentary", "refined_commentary"])

    config = RunConfig(
        **options,
        experiment_name=name,
        generation=GenerationConfig(**generation),
        retrieval=RetrievalConfig(**retrieval),
        eval_config=evaluation,
    )
    if config.generation.prompt_mode not in {"zeroshot", "icl"}:
        raise ValueError(f"Unknown generation prompt mode {config.generation.prompt_mode!r}.")
    if config.embed_batch_size < 1 or config.retrieval.top_k < 1:
        raise ValueError("Embedding batch size and retrieval.top_k must be positive.")
    return config


def load_experiments_from_yaml(path: str | Path) -> tuple[dict, list[RunConfig]]:
    path = Path(path)
    document = _read_yaml(path)
    unexpected = document.keys() - {"suite", "defaults_file", "base", "experiments"}
    if unexpected:
        raise ValueError(f"{path}: unknown suite fields {sorted(unexpected)}.")

    defaults = {}
    if "defaults_file" in document:
        filename = document["defaults_file"]
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError(f"{path}: defaults_file must be a file path.")
        defaults_path = path.parent / filename
        defaults = _normalize_layer(_read_yaml(defaults_path))
    base = _merge(defaults, _normalize_layer(_mapping(document.get("base", {}), "base")))
    suite = _mapping(document.get("suite", {}), "suite")
    if not isinstance(suite.get("group_runs", True), bool):
        raise ValueError(f"{path}: suite.group_runs must be true or false.")
    experiments = document.get("experiments")
    if not isinstance(experiments, list) or not experiments:
        raise ValueError(f"{path}: experiments must be a non-empty list.")

    runs = []
    seen_names = set()
    for entry in experiments:
        overrides = _mapping(entry, "experiment").copy()
        name = overrides.pop("name", None)
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{path}: each experiment needs a name.")
        name = name.strip()
        if name in seen_names:
            raise ValueError(f"{path}: repeated experiment name {name!r}.")
        seen_names.add(name)
        try:
            options = _merge(base, _normalize_layer(overrides))
            runs.append(_build_run(options, name))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path} [{name}]: {exc}") from exc

    return suite, runs
