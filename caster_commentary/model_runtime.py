from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path
from typing import List

import numpy as np
import torch


def resolve_device(device_str: str) -> torch.device:
    device_str = (device_str or "auto").strip().lower()
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if device_str == "cpu":
        return torch.device("cpu")
    if device_str.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_str)
    if device_str == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_torch_dtype(name: str) -> torch.dtype:
    normalized = (name or "bfloat16").lower()
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if normalized not in mapping:
        raise ValueError(f"Unsupported torch dtype: {name}")
    return mapping[normalized]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_api_keys(env_var: str, file_path: str | None = None) -> List[str]:
    keys: List[str] = []

    env_val = os.getenv(env_var, "").strip()
    if env_val:
        if env_val.startswith("["):
            try:
                parsed = json.loads(env_val)
                if isinstance(parsed, list):
                    keys.extend([str(x).strip() for x in parsed if str(x).strip()])
            except Exception:
                pass
        if not keys:
            parts = re.split(r"[\n,]", env_val)
            keys.extend([p.strip() for p in parts if p.strip()])

    if file_path:
        fp = Path(file_path)
        if fp.exists():
            raw = fp.read_text(encoding="utf-8").strip()
            if raw:
                if raw.startswith("["):
                    try:
                        parsed = json.loads(raw)
                        if isinstance(parsed, list):
                            keys.extend([str(x).strip() for x in parsed if str(x).strip()])
                    except Exception:
                        pass

                if not keys:
                    for line in raw.splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        if line.startswith("#") or line.startswith("//"):
                            continue
                        keys.append(line)

    deduped: List[str] = []
    seen = set()
    for key in keys:
        if key not in seen:
            deduped.append(key)
            seen.add(key)
    return deduped


def strip_json_fence(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text
