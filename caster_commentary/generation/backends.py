"""Generation backends for local Hugging Face and OpenRouter chat models."""
from __future__ import annotations

import concurrent.futures
import itertools
import json
import logging
import math
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import requests
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from caster_commentary.experiments.settings import GenerationConfig
from caster_commentary.model_runtime import (
    load_api_keys,
    resolve_device,
    resolve_torch_dtype,
    strip_json_fence,
)

logger = logging.getLogger(__name__)


@dataclass
class GenerationRequest:
    request_id: str
    user_prompt: str
    metadata: Dict[str, Any]
    system_prompt: str = ""
    messages: Optional[List[Dict[str, str]]] = None


@dataclass
class GenerationResponse:
    request_id: str
    text: str
    raw_text: str
    backend: str
    model_name: str
    latency_seconds: float
    error: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str] = None
    native_finish_reason: Optional[str] = None


class BaseGenerator:
    backend_name: str = "base"

    def generate_many(self, requests: List[GenerationRequest]) -> List[GenerationResponse]:
        raise NotImplementedError


class OpenRouterGenerator(BaseGenerator):
    backend_name = "openrouter"

    def __init__(self, config: GenerationConfig) -> None:
        self.config = config
        self.api_keys = load_api_keys(config.api_keys_env, config.api_keys_file)
        if not self.api_keys:
            raise ValueError(
                f"No OpenRouter API keys found. Set {config.api_keys_env} or provide --api-keys-file."
            )
        self._key_cycle = itertools.cycle(self.api_keys)
        self._key_lock = threading.Lock()
        self.max_workers = config.max_workers or len(self.api_keys)

    def _next_api_key(self) -> str:
        with self._key_lock:
            return next(self._key_cycle)

    @staticmethod
    def _output_schema() -> Dict[str, Any]:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "GeneratedCommentary",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "commentary": {"type": "string"},
                    },
                    "required": ["commentary"],
                    "additionalProperties": False,
                },
            },
        }

    @staticmethod
    def _safe_json_dumps(obj: Any, max_chars: int = 4000) -> str:
        try:
            text = json.dumps(obj, ensure_ascii=False)
        except Exception:
            text = repr(obj)
        if len(text) > max_chars:
            return text[: max_chars - 3] + "..."
        return text

    @classmethod
    def _coerce_content_to_text(cls, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            parts: List[str] = []
            for item in value:
                txt = cls._coerce_content_to_text(item)
                if txt:
                    parts.append(txt)
                    continue
                if isinstance(item, dict):
                    for k in ("text", "content", "value", "output_text"):
                        v = item.get(k)
                        if isinstance(v, str) and v.strip():
                            parts.append(v)
                            break
            return "\n".join(p for p in parts if p).strip()
        if isinstance(value, dict):
            for k in ("text", "content", "value", "output_text", "commentary"):
                v = value.get(k)
                if isinstance(v, str) and v.strip():
                    return v
            return cls._safe_json_dumps(value)
        return str(value)

    @staticmethod
    def _clean_text(text: str) -> str:
        text = strip_json_fence(text or "").strip()

        text = re.sub(r"<\|[^>]+\|>", " ", text)
        text = re.sub(r"</?(?:assistant|final|answer|response)>", " ", text, flags=re.IGNORECASE)

        text = re.sub(
            r"^\s*(?:final\s+answer|answer|commentary)\s*:\s*", "", text, flags=re.IGNORECASE
        )

        text = re.sub(r"\s+", " ", text).strip()
        return text

    @classmethod
    def _extract_generated_text(cls, raw_content: Any) -> str:
        text = cls._clean_text(cls._coerce_content_to_text(raw_content))

        if text:
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    for k in ("commentary", "answer", "text", "content", "output_text"):
                        v = parsed.get(k)
                        if isinstance(v, str) and v.strip():
                            return cls._clean_text(v)
                elif isinstance(parsed, list):
                    for item in parsed:
                        cand = cls._extract_generated_text(item)
                        if cand:
                            return cand
            except Exception:
                pass

        if "{" in text and "}" in text:
            m = re.search(r"\{.*\}", text)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                    if isinstance(parsed, dict):
                        for k in ("commentary", "answer", "text", "content", "output_text"):
                            v = parsed.get(k)
                            if isinstance(v, str) and v.strip():
                                return cls._clean_text(v)
                except Exception:
                    pass

        return text

    @classmethod
    def _extract_choice_payload(
        cls, data: Dict[str, Any]
    ) -> Tuple[
        str, str, Optional[str], Optional[str], Optional[Dict[str, Any]], Optional[Dict[str, Any]]
    ]:
        choices = data.get("choices") or []
        choice = choices[0] if isinstance(choices, list) and choices else {}
        if not isinstance(choice, dict):
            choice = {}

        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        content = message.get("content")
        if content in (None, "", []):
            content = choice.get("text")
        if content in (None, "", []):
            content = data.get("output_text")

        parsed_text = cls._extract_generated_text(content)
        debug_raw = cls._coerce_content_to_text(content).strip()

        if not debug_raw:
            reasoning = message.get("reasoning") or message.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning.strip():
                debug_raw = "[reasoning_only]\n" + reasoning.strip()
            elif reasoning:
                debug_raw = "[reasoning_only]\n" + cls._safe_json_dumps(reasoning)
            else:
                debug_raw = cls._safe_json_dumps({"choice": choice})

        return (
            parsed_text,
            debug_raw,
            choice.get("finish_reason"),
            choice.get("native_finish_reason"),
            choice,
            message,
        )

    def _is_invalid_generation(
        self,
        *,
        parsed_text: str,
        raw_text: str,
        finish_reason: Optional[str],
        usage: Optional[Dict[str, Any]],
    ) -> Tuple[bool, Optional[str]]:
        text = (parsed_text or "").strip()
        raw = (raw_text or "").strip()

        if not text:
            return True, "empty_text"

        word_count = len(re.findall(r"\S+", text))
        if len(text) < int(self.config.openrouter_min_valid_chars) or word_count < int(
            self.config.openrouter_min_valid_words
        ):
            return True, "too_short"

        if text in {"{", "}", "[", "]", '"', "'", "```"}:
            return True, "malformed_stub"

        if finish_reason == "length" and (len(text) < 32 or word_count < 6):
            return True, "length_truncated"

        if raw.startswith("[reasoning_only]") and word_count < 3:
            return True, "reasoning_only_without_final"

        return False, None

    def _build_payload(self, request: GenerationRequest, max_tokens: int) -> Dict[str, Any]:
        messages = request.messages or [
            {"role": "system", "content": request.system_prompt or self.config.system_prompt},
            {"role": "user", "content": request.user_prompt},
        ]
        payload: Dict[str, Any] = {
            "model": self.config.model_name_or_path,
            "messages": messages,
            "max_tokens": int(max_tokens),
        }
        if not self.config.omit_sampling_params:
            payload["temperature"] = self.config.temperature
            payload["top_p"] = self.config.top_p
        if self.config.provider_order:
            payload["provider"] = {"order": list(self.config.provider_order)}
        if self.config.structured_output:
            payload["response_format"] = self._output_schema()
            payload["plugins"] = [{"id": "response-healing"}]
        return payload

    def _next_retry_max_tokens(self, current: int) -> int:
        factor = float(self.config.openrouter_retry_max_tokens_factor or 2.0)
        cap = int(self.config.openrouter_retry_max_tokens_cap or 2048)
        nxt = int(math.ceil(current * factor))
        nxt = max(current + 1, nxt)
        return min(cap, nxt)

    def _single_call(self, request: GenerationRequest) -> GenerationResponse:
        last_err: Optional[str] = None
        start_time = time.perf_counter()

        current_max_tokens = int(self.config.max_new_tokens)

        for attempt in range(1, self.config.max_retries + 1):
            payload = self._build_payload(request, max_tokens=current_max_tokens)

            api_key = self._next_api_key()
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            if self.config.http_referer:
                headers["HTTP-Referer"] = self.config.http_referer
            if self.config.x_openrouter_title:
                headers["X-OpenRouter-Title"] = self.config.x_openrouter_title

            try:
                resp = requests.post(
                    self.config.api_base_url,
                    headers=headers,
                    json=payload,
                    timeout=self.config.timeout_seconds,
                )
                resp.raise_for_status()
                data = resp.json()

                (
                    parsed_text,
                    debug_raw,
                    finish_reason,
                    native_finish_reason,
                    choice,
                    message,
                ) = self._extract_choice_payload(data)
                usage = data.get("usage")

                should_retry, reason = self._is_invalid_generation(
                    parsed_text=parsed_text,
                    raw_text=debug_raw,
                    finish_reason=finish_reason,
                    usage=usage,
                )

                if (
                    should_retry
                    and self.config.openrouter_retry_on_invalid
                    and attempt < self.config.max_retries
                ):
                    last_err = (
                        f"attempt={attempt}: invalid_generation:{reason}; "
                        f"finish_reason={finish_reason}; native_finish_reason={native_finish_reason}"
                    )
                    logger.warning(
                        "OpenRouter generation invalid for %s (%s). Retrying with larger max_tokens (current=%d).",
                        request.request_id,
                        last_err,
                        current_max_tokens,
                    )
                    current_max_tokens = self._next_retry_max_tokens(current_max_tokens)
                    time.sleep(min(2 * attempt, 8))
                    continue

                if should_retry:
                    last_err = (
                        f"attempt={attempt}: invalid_generation:{reason}; "
                        f"finish_reason={finish_reason}; native_finish_reason={native_finish_reason}"
                    )

                return GenerationResponse(
                    request_id=request.request_id,
                    text=parsed_text,
                    raw_text=debug_raw,
                    backend=self.backend_name,
                    model_name=self.config.model_name_or_path,
                    latency_seconds=time.perf_counter() - start_time,
                    error=last_err if should_retry else None,
                    usage=usage,
                    finish_reason=finish_reason,
                    native_finish_reason=native_finish_reason,
                )
            except Exception as exc:
                last_err = f"attempt={attempt}: {exc}"
                logger.warning(
                    "OpenRouter generation failed for %s (%s)", request.request_id, last_err
                )
                if attempt < self.config.max_retries:
                    time.sleep(min(2 * attempt, 8))

        return GenerationResponse(
            request_id=request.request_id,
            text="",
            raw_text="",
            backend=self.backend_name,
            model_name=self.config.model_name_or_path,
            latency_seconds=time.perf_counter() - start_time,
            error=last_err,
            usage=None,
            finish_reason=None,
            native_finish_reason=None,
        )

    def generate_many(self, requests: List[GenerationRequest]) -> List[GenerationResponse]:
        if not requests:
            return []
        results: Dict[str, GenerationResponse] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_map = {
                executor.submit(self._single_call, req): req.request_id for req in requests
            }
            for future in tqdm(
                concurrent.futures.as_completed(future_map),
                total=len(future_map),
                desc=f"Generate[{self.backend_name}]",
                unit="req",
            ):
                result = future.result()
                results[result.request_id] = result
        return [results[req.request_id] for req in requests]


class LocalHFGenerator(BaseGenerator):
    backend_name = "local_hf"

    def __init__(self, config: GenerationConfig) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        self.dtype = resolve_torch_dtype(config.torch_dtype)

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                config.model_name_or_path,
                trust_remote_code=config.trust_remote_code,
                use_fast=config.use_fast_tokenizer,
            )
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(
                config.model_name_or_path,
                trust_remote_code=config.trust_remote_code,
                use_fast=False,
            )

        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token

        model_kwargs = {
            "trust_remote_code": config.trust_remote_code,
            "torch_dtype": self.dtype,
            "low_cpu_mem_usage": True,
        }
        if config.attn_implementation:
            model_kwargs["attn_implementation"] = config.attn_implementation

        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                config.model_name_or_path, **model_kwargs
            )
        except Exception:
            model_kwargs.pop("attn_implementation", None)
            self.model = AutoModelForCausalLM.from_pretrained(
                config.model_name_or_path, **model_kwargs
            )

        self.model.eval().to(self.device)
        logger.info(
            "Loaded local generation model from %s on %s", config.model_name_or_path, self.device
        )

    def _build_input_text(self, request: GenerationRequest) -> str:
        messages = request.messages or [
            {"role": "system", "content": request.system_prompt or self.config.system_prompt},
            {"role": "user", "content": request.user_prompt},
        ]
        if (
            self.config.use_chat_template
            and hasattr(self.tokenizer, "apply_chat_template")
            and self.tokenizer.chat_template
        ):
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

        parts: List[str] = []
        for msg in messages:
            role = (msg.get("role") or "user").capitalize()
            content = msg.get("content") or ""
            parts.append(f"[{role}]\n{content}")
        parts.append("[Assistant]\n")
        return "\n\n".join(parts)

    @staticmethod
    def _clean_output(text: str) -> str:
        text = (text or "").strip()
        if text.lower().startswith("commentary:"):
            text = text.split(":", 1)[1].strip()
        return text

    @torch.inference_mode()
    def generate_many(self, requests: List[GenerationRequest]) -> List[GenerationResponse]:
        if not requests:
            return []

        results: List[GenerationResponse] = []
        for req in tqdm(requests, desc=f"Generate[{self.backend_name}]", unit="req"):
            prompt = self._build_input_text(req)
            start_time = time.perf_counter()
            enc = self.tokenizer(
                prompt,
                padding=True,
                truncation=True,
                max_length=self.config.max_input_length,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)

            gen_kwargs: Dict[str, object] = {
                "max_new_tokens": self.config.max_new_tokens,
                "do_sample": self.config.do_sample,
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }
            if not self.config.do_sample:
                gen_kwargs.pop("temperature", None)
                gen_kwargs.pop("top_p", None)

            outputs = self.model.generate(
                input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs
            )
            prompt_length = input_ids.shape[1]
            raw_text = self.tokenizer.decode(outputs[0][prompt_length:], skip_special_tokens=True)
            elapsed = time.perf_counter() - start_time

            clean_text = self._clean_output(raw_text)
            results.append(
                GenerationResponse(
                    request_id=req.request_id,
                    text=clean_text,
                    raw_text=raw_text,
                    backend=self.backend_name,
                    model_name=self.config.model_name_or_path,
                    latency_seconds=float(elapsed),
                    error=None,
                    usage=None,
                    finish_reason=None,
                    native_finish_reason=None,
                )
            )

        return results


def create_generator(config: GenerationConfig) -> BaseGenerator:
    backend = config.backend.lower().strip()
    if backend == "openrouter":
        return OpenRouterGenerator(config)
    if backend == "local_hf":
        return LocalHFGenerator(config)
    raise ValueError(f"Unsupported generation backend: {config.backend}")
