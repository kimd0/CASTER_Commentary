"""Settings shared by the YAML loader and experiment stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

SUPPORTED_METRICS: Tuple[str, ...] = ("bleu4", "meteor", "rougeL", "bertscore")
_METRIC_ALIASES = {
    "bleu4": "bleu4",
    "bleu-4": "bleu4",
    "meteor": "meteor",
    "rougel": "rougeL",
    "rouge-l": "rougeL",
    "rouge_l": "rougeL",
    "bertscore": "bertscore",
    "bert-score": "bertscore",
}


def _normalize_metric_name(name: Any) -> str:
    key = str(name).strip()
    if not key:
        raise ValueError("Metric names must be non-empty strings.")
    norm = _METRIC_ALIASES.get(key.lower())
    if norm is None:
        supported = ", ".join(SUPPORTED_METRICS)
        raise ValueError(f"Unsupported metric: {name!r}. Supported metrics: {supported}")
    return norm


@dataclass
class EvalConfig:
    metrics: List[str] = field(default_factory=lambda: list(SUPPORTED_METRICS))
    bertscore_lang: str = "en"
    bertscore_model_type: Optional[str] = None
    bertscore_batch_size: int = 16
    bertscore_rescale_baseline: bool = True
    bertscore_device: str = "auto"
    bertscore_max_length: Optional[int] = 512
    lowercase: bool = False
    normalize_whitespace: bool = True

    def __post_init__(self) -> None:
        normalized: List[str] = []
        seen = set()
        for metric in self.metrics or []:
            canon = _normalize_metric_name(metric)
            if canon not in seen:
                normalized.append(canon)
                seen.add(canon)
        self.metrics = normalized or list(SUPPORTED_METRICS)

        self.bertscore_batch_size = max(1, int(self.bertscore_batch_size))
        if self.bertscore_max_length is not None:
            self.bertscore_max_length = int(self.bertscore_max_length)
            if self.bertscore_max_length <= 0:
                raise ValueError("bertscore_max_length must be a positive integer or None.")
        self.bertscore_device = str(self.bertscore_device or "auto")
        self.bertscore_lang = str(self.bertscore_lang or "en")


@dataclass
class GenerationConfig:
    backend: str
    model_name_or_path: str
    system_prompt: str = ""
    prompt_mode: str = "icl"
    temperature: float = 0.1
    top_p: float = 0.9
    omit_sampling_params: bool = False
    max_new_tokens: int = 96
    api_base_url: str = "https://openrouter.ai/api/v1/chat/completions"
    api_keys_env: str = "OPENROUTER_API_KEYS"
    api_keys_file: Optional[str] = None
    provider_order: Optional[List[str]] = None
    http_referer: Optional[str] = None
    x_openrouter_title: Optional[str] = None
    timeout_seconds: int = 90
    max_retries: int = 3
    max_workers: Optional[int] = None
    structured_output: bool = False
    batch_size: int = 4
    max_input_length: int = 8192
    trust_remote_code: bool = True
    use_fast_tokenizer: bool = True
    torch_dtype: str = "bfloat16"
    attn_implementation: Optional[str] = "flash_attention_2"
    device: str = "auto"
    do_sample: bool = False
    use_chat_template: bool = True

    openrouter_min_valid_chars: int = 8
    openrouter_min_valid_words: int = 2
    openrouter_retry_max_tokens_factor: float = 2.0
    openrouter_retry_max_tokens_cap: int = 2048
    openrouter_retry_on_invalid: bool = True


@dataclass
class RetrievalConfig:
    mode: str = "semantic"
    top_k: int = 5
    overfetch: int = 30
    filter_same_tag: bool = True
    exclude_same_match: bool = True
    require_answer: bool = True
    index_context_mode: str = "train_input"
    query_context_mode: str = "train_input"
    example_context_mode: str = "train_input"
    target_context_mode: str = "train_input"
    max_test: int = 0
    test_sample_ratio: float = 1.0
    answer_key_priority: List[str] | None = None

    def __post_init__(self) -> None:
        mode = (self.mode or "semantic").strip().lower()
        if mode in {"semantic", "dense", "embedding", "ann", "vector"}:
            self.mode = "semantic"
        elif mode in {"random", "rand", "random_retrieval"}:
            self.mode = "random"
        elif mode in {"bm25", "sparse", "lexical"}:
            self.mode = "bm25"
        else:
            raise ValueError(f"Unknown retrieval mode {mode!r}.")

        for key in (
            "index_context_mode",
            "query_context_mode",
            "example_context_mode",
            "target_context_mode",
        ):
            value = getattr(self, key)
            if value not in {
                "train_input",
                "current_only",
                "prev_plus_current",
                "prev_comment_plus_current",
            }:
                raise ValueError(f"Unknown retrieval.{key} {value!r}.")


@dataclass
class RunConfig:
    embed_checkpoint: str
    train_file: str
    test_file: str
    output_dir: str
    generation: GenerationConfig
    experiment_name: str = ""
    valid_file: Optional[str] = None
    eval_mode: str = "generation"
    eval_config: EvalConfig = field(default_factory=EvalConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)

    embed_backend: str = "local_hf"
    embed_pooling: str = "auto"
    embed_api_base_url: str = "https://openrouter.ai/api/v1/embeddings"
    embed_api_keys_env: str = "OPENROUTER_API_KEYS"
    embed_api_keys_file: Optional[str] = None
    embed_provider_only: Optional[List[str]] = None
    embed_timeout_seconds: int = 60
    embed_max_retries: int = 3
    embed_max_workers: Optional[int] = None
    device: str = "auto"
    embed_batch_size: int = 32
    embed_max_length: int = 3072
    trust_remote_code: bool = True
    use_fast_tokenizer: bool = True
    torch_dtype: str = "bfloat16"
    attn_implementation: Optional[str] = "flash_attention_2"
    keep_temp_db: bool = False
    seed: int = 42
    log_level: str = "INFO"

    @property
    def embedding_key_env(self) -> str:
        return self.embed_api_keys_env or self.generation.api_keys_env or "OPENROUTER_API_KEYS"

    @property
    def embedding_key_file(self) -> Optional[str]:
        return self.embed_api_keys_file or self.generation.api_keys_file

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
