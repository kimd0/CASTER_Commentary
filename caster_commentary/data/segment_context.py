"""Accessors for prepared segment JSONL records and Chroma metadata."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, Optional, Tuple

EXCLUDE_KEYS_EXACT = {
    "embedding",
    "refined_embedding",
    "teacher_emb",
    "teacher_embs",
}


def get_str(d: Dict[str, Any], k: str) -> str:
    v = d.get(k)
    return v.strip() if isinstance(v, str) else ""


def safe_int(x: Any) -> Optional[int]:
    try:
        if x is None:
            return None
        return int(x)
    except Exception:
        return None


def get_match_id(d: Dict[str, Any]) -> str:
    v = d.get("match_id")
    if isinstance(v, str) and v:
        return v
    meta = d.get("meta")
    if isinstance(meta, dict):
        mv = meta.get("match_id")
        if isinstance(mv, str) and mv:
            return mv
    return ""


def get_seg_index(d: Dict[str, Any]) -> Optional[int]:
    v = d.get("seg_index")
    if v is None:
        meta = d.get("meta")
        if isinstance(meta, dict):
            v = meta.get("seg_index")
    try:
        return int(v) if v is not None else None
    except Exception:
        return None


def build_input_text(entry: Dict[str, Any], mode: str = "train_input") -> str:
    if isinstance(entry.get("text"), str) and entry["text"].strip():
        return entry["text"].strip()

    prev_ctx = get_str(entry, "previous_state_context")
    prev_comment = get_str(entry, "previous_commentary")
    curr_ctx = get_str(entry, "current_state_context")
    tag = get_str(entry, "tag")

    if mode == "current_only":
        text_input = curr_ctx
    elif mode == "prev_plus_current":
        text_input = (prev_ctx + "\n" + curr_ctx).strip() if prev_ctx else curr_ctx
    elif mode == "prev_comment_plus_current":
        text_input = ""
        if prev_comment:
            text_input += f"## Previous Commentary: {prev_comment}\n"
        text_input += curr_ctx
        text_input = text_input.strip()
    else:
        text_input = ""
        if prev_ctx:
            text_input += f"{prev_ctx}\n"
            text_input += f"## Previous Commentary: {prev_comment}\n"
        text_input += curr_ctx
        text_input = text_input.strip()

    if tag and ("## Commentary Intent" not in text_input) and ("Tag:" not in text_input):
        text_input = (text_input + f"\n\n## Commentary Intent\nTag: {tag}\n").strip()

    return text_input


def pick_answer(entry_or_meta: Dict[str, Any], answer_key_priority: Iterable[str]) -> str:
    for key in answer_key_priority:
        value = entry_or_meta.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def pick_commentary(meta: Dict[str, Any]) -> Tuple[str, str]:
    return get_str(meta, "commentary"), get_str(meta, "refined_commentary")


def make_id(split: str, entry: Dict[str, Any], line_no: int) -> str:
    match_id = entry.get("match_id") or (entry.get("meta") or {}).get("match_id")
    seg_index = get_seg_index(entry)

    if match_id is not None and seg_index is not None:
        return f"{split}:{match_id}:{seg_index}"
    if match_id is not None:
        return f"{split}:{match_id}:line{line_no}"
    return f"{split}:line{line_no}"


def _is_embedding_like_list(key: str, val: Any) -> bool:
    if not isinstance(val, (list, tuple)):
        return False
    if len(val) == 0:
        return False
    if "embedding" not in (key or "").lower():
        return False
    return isinstance(val[0], (int, float))


def _to_primitive_or_json(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (str, int, float, bool)):
        return val
    try:
        return json.dumps(val, ensure_ascii=False)
    except Exception:
        return str(val)


def make_metadata(
    split: str, entry: Dict[str, Any], source_file: str, line_no: int
) -> Dict[str, Any]:
    md: Dict[str, Any] = {}
    for k, v in entry.items():
        if k in EXCLUDE_KEYS_EXACT:
            continue
        if _is_embedding_like_list(k, v):
            continue
        pv = _to_primitive_or_json(v)
        if pv is None:
            continue
        md[k] = pv

    md["split"] = split
    md["source_file"] = os.path.basename(source_file)
    md["source_line"] = int(line_no)

    if "seg_index" in md:
        si = safe_int(md["seg_index"])
        if si is not None:
            md["seg_index"] = si

    return md


def reconstruct_context_from_meta(
    meta: Dict[str, Any], fallback_doc: str, mode: str = "train_input"
) -> str:
    prev_ctx = get_str(meta, "previous_state_context")
    curr_ctx = get_str(meta, "current_state_context")

    if prev_ctx or curr_ctx:
        return build_input_text(meta, mode=mode)

    return (fallback_doc or "").strip()
