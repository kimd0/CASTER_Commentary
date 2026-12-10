"""Replay-context encoders, pooling and embedding backends."""
from __future__ import annotations

import itertools
import logging
import threading
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence

import requests
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from caster_commentary.experiments.settings import RunConfig
from caster_commentary.model_runtime import load_api_keys, resolve_device, resolve_torch_dtype

logger = logging.getLogger(__name__)

torch.backends.cuda.matmul.allow_tf32 = True
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass


class BaseEmbedder:
    """Minimal embedder interface used across ingestion + retrieval."""

    batch_size_hint: int = 32

    def embed_texts_as_list(self, texts: Sequence[str]) -> List[List[float]]:
        raise NotImplementedError


def _is_decoder_like(config) -> bool:
    """Heuristics to pick pooling/padding."""

    if config is None:
        return False

    if bool(getattr(config, "is_decoder", False)):
        return True

    model_type = str(getattr(config, "model_type", "") or "").lower()
    if model_type in {
        "llama",
        "qwen2",
        "qwen3",
        "mistral",
        "gpt2",
        "gpt_neox",
        "falcon",
        "phi",
        "phi3",
        "gemma",
        "granite",
        "mixtral",
    }:
        return True

    arch = getattr(config, "architectures", None)
    if isinstance(arch, list):
        for a in arch:
            if isinstance(a, str) and "causallm" in a.lower():
                return True

    return False


class HFEmbeddingModel(BaseEmbedder):
    """Local HuggingFace embedding model."""

    def __init__(
        self,
        model_id_or_path: str,
        *,
        device: str = "auto",
        max_length: int = 3072,
        pooling: str = "auto",
        trust_remote_code: bool = True,
        use_fast_tokenizer: bool = True,
        torch_dtype: str = "bfloat16",
        attn_implementation: str | None = "flash_attention_2",
    ) -> None:
        self.model_id_or_path = str(model_id_or_path)
        self.device = resolve_device(device)
        self.max_length = int(max_length)
        self.dtype = resolve_torch_dtype(torch_dtype)

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id_or_path,
                trust_remote_code=trust_remote_code,
                use_fast=use_fast_tokenizer,
                fix_mistral_regex=True,
            )
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id_or_path,
                trust_remote_code=trust_remote_code,
                use_fast=False,
                fix_mistral_regex=True,
            )

        model_kwargs = {
            "trust_remote_code": trust_remote_code,
            "torch_dtype": self.dtype,
        }
        if attn_implementation:
            model_kwargs["attn_implementation"] = attn_implementation

        try:
            self.model = AutoModel.from_pretrained(self.model_id_or_path, **model_kwargs)
        except Exception:
            model_kwargs.pop("attn_implementation", None)
            self.model = AutoModel.from_pretrained(self.model_id_or_path, **model_kwargs)

        if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False

        pooling_norm = (pooling or "auto").strip().lower()
        if pooling_norm in {"auto", ""}:
            pooling_norm = (
                "last_token" if _is_decoder_like(getattr(self.model, "config", None)) else "mean"
            )
        if pooling_norm not in {"last_token", "mean"}:
            raise ValueError(f"Unsupported pooling strategy: {pooling}")
        self.pooling = pooling_norm

        if self.pooling == "last_token":
            self.tokenizer.padding_side = "left"
            self.tokenizer.truncation_side = "left"
        else:
            self.tokenizer.padding_side = "right"
            self.tokenizer.truncation_side = "right"

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token

        self.model.eval().to(self.device)

        logger.info(
            "Loaded HF embedder | model=%s | device=%s | pooling=%s | max_length=%d",
            self.model_id_or_path,
            self.device,
            self.pooling,
            self.max_length,
        )

    @staticmethod
    def _last_token_pool(
        last_hidden_states: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
        if left_padding:
            return last_hidden_states[:, -1]
        seq_lens = attention_mask.sum(dim=1) - 1
        bsz = last_hidden_states.size(0)
        return last_hidden_states[torch.arange(bsz, device=last_hidden_states.device), seq_lens]

    @staticmethod
    def _mean_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden_states.dtype)
        summed = (last_hidden_states * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-6)
        return summed / denom

    @torch.inference_mode()
    def embed_texts(self, texts: Sequence[str]) -> torch.Tensor:
        text_list = list(texts)
        if not text_list:
            return torch.empty(0, 0)

        tok = self.tokenizer(
            text_list,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            pad_to_multiple_of=8,
            return_tensors="pt",
        )
        input_ids = tok["input_ids"].to(self.device, non_blocking=True)
        attn = tok["attention_mask"].to(self.device, non_blocking=True)

        with torch.autocast(
            device_type="cuda", dtype=self.dtype, enabled=(self.device.type == "cuda")
        ):
            out = self.model(input_ids=input_ids, attention_mask=attn)
            if not hasattr(out, "last_hidden_state"):
                raise RuntimeError("Embedding model output does not contain last_hidden_state.")

            if self.pooling == "last_token":
                emb = self._last_token_pool(out.last_hidden_state, attn)
            else:
                emb = self._mean_pool(out.last_hidden_state, attn)

            emb = F.normalize(emb, p=2, dim=1)

        return emb.float().cpu()

    def embed_texts_as_list(self, texts: Sequence[str]) -> List[List[float]]:
        return self.embed_texts(texts).numpy().tolist()


@dataclass
class OpenRouterEmbeddingConfig:
    model: str
    api_base_url: str = "https://openrouter.ai/api/v1/embeddings"
    api_keys_env: str = "OPENROUTER_API_KEYS"
    api_keys_file: Optional[str] = None
    provider_only: Optional[List[str]] = None
    timeout_seconds: int = 60
    max_retries: int = 3
    max_workers: Optional[int] = None
    encoding_format: str = "float"


class OpenRouterEmbeddingModel(BaseEmbedder):
    """Embedding model via OpenRouter embeddings endpoint."""

    def __init__(self, cfg: OpenRouterEmbeddingConfig) -> None:
        self.cfg = cfg
        self.api_keys = load_api_keys(cfg.api_keys_env, cfg.api_keys_file)
        if not self.api_keys:
            raise ValueError(
                f"No OpenRouter API keys found. Set {cfg.api_keys_env} or provide embed_api_keys_file."
            )

        self._key_cycle = itertools.cycle(self.api_keys)
        self._key_lock = threading.Lock()
        self.max_workers = int(cfg.max_workers or len(self.api_keys))
        self.batch_size_hint = 64

    def _next_api_key(self) -> str:
        with self._key_lock:
            return next(self._key_cycle)

    def _single_call(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []

        payload: dict = {
            "model": self.cfg.model,
            "input": list(texts),
            "encoding_format": self.cfg.encoding_format,
        }
        if self.cfg.provider_only:
            payload["provider"] = {"only": list(self.cfg.provider_only)}

        last_err: Optional[str] = None
        for attempt in range(1, int(self.cfg.max_retries) + 1):
            api_key = self._next_api_key()
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            try:
                resp = requests.post(
                    self.cfg.api_base_url,
                    headers=headers,
                    json=payload,
                    timeout=self.cfg.timeout_seconds,
                )
                resp.raise_for_status()
                data = resp.json()
                items = data.get("data")
                if not isinstance(items, list):
                    raise RuntimeError(
                        f"OpenRouter embeddings response missing 'data' list: {data}"
                    )

                items_sorted = sorted(items, key=lambda x: int(x.get("index", 0)))
                embs: List[List[float]] = []
                for it in items_sorted:
                    emb = it.get("embedding")
                    if not isinstance(emb, list) or not emb:
                        raise RuntimeError(f"Invalid embedding item: {it}")
                    embs.append([float(v) for v in emb])

                if len(embs) != len(texts):
                    raise RuntimeError(
                        f"Embedding count mismatch: got={len(embs)} expected={len(texts)}"
                    )

                return embs
            except Exception as exc:
                last_err = f"attempt={attempt}: {exc}"
                logger.warning("OpenRouter embeddings failed (%s)", last_err)
                time.sleep(min(2 * attempt, 10))

        raise RuntimeError(f"OpenRouter embeddings failed after retries: {last_err}")

    def embed_texts_as_list(self, texts: Sequence[str]) -> List[List[float]]:
        return self._single_call(texts)


EmbeddingModel = HFEmbeddingModel


def create_embedder_from_run_config(config: RunConfig) -> BaseEmbedder:
    backend = (config.embed_backend or "local_hf").strip().lower()
    if backend in {"hf", "huggingface", "local", "local_hf"}:
        model = HFEmbeddingModel(
            config.embed_checkpoint,
            device=config.device,
            max_length=int(config.embed_max_length),
            pooling=config.embed_pooling,
            trust_remote_code=config.trust_remote_code,
            use_fast_tokenizer=config.use_fast_tokenizer,
            torch_dtype=config.torch_dtype,
            attn_implementation=config.attn_implementation,
        )
        model.batch_size_hint = max(1, int(config.embed_batch_size))
        return model

    if backend in {"openrouter", "or"}:
        return OpenRouterEmbeddingModel(
            OpenRouterEmbeddingConfig(
                model=config.embed_checkpoint,
                api_base_url=config.embed_api_base_url,
                api_keys_env=config.embedding_key_env,
                api_keys_file=config.embedding_key_file,
                provider_only=config.embed_provider_only,
                timeout_seconds=int(config.embed_timeout_seconds),
                max_retries=int(config.embed_max_retries),
                max_workers=config.embed_max_workers,
            )
        )

    raise ValueError(f"Unsupported embed_backend: {backend}")
