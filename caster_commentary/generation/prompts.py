"""Chat templates and demonstration selection for the nine discourse tags."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

TAG_DEFINITIONS: Dict[str, str] = {
    "ACTION_CALL": "Immediate calling of ongoing actions such as engagements, drops, spell usage, and micro.",
    "STATUS_REPORT": "Reporting game state without calling an immediate action, such as resources, expansions, tech, army, or vision.",
    "PREDICTION": "Forecasting future or conditional outcomes.",
    "EVALUATION": "Judging the quality or value of a play, decision, or engagement.",
    "CAUSAL_EXPLAIN": "Explaining reasons, motivations, or causality behind a situation or choice.",
    "ALTERNATIVES": "Counterfactuals or alternative choices.",
    "SUMMARY": "Recap or summary of a segment, fight, or overall game state.",
    "CAST_BANTER": "Off-topic banter, jokes, or player stories not directly tied to gameplay information.",
    "PRODUCTION_CHAT": "Production or observer talk regarding camera, observing, broadcast UI, or setup.",
}

DEFAULT_SYSTEM_PROMPT = ""

ICL_SAME_TAG_SYSTEM_PROMPT = """You are an expert StarCraft: Brood War esports caster.
Write the next commentary line in the same voice as the reference assistant lines.
Prefer close imitation of wording, rhythm, discourse flow, and sentence shape over free paraphrase.
Use the Target Context as grounding, but do not invent unsupported new events, units, or outcomes.
Output only one short commentary line. No headings, bullets, lists, analysis, reasoning, or explanations."""

ICL_MIXED_TAG_SYSTEM_PROMPT = """You are an expert StarCraft: Brood War esports caster.
Follow the strongest reference examples closely in wording, rhythm, sentence length, information focus, and caster tone.
Stay faithful to the Target Context and do not add unsupported new facts, events, units, or outcomes.
Keep placeholders such as [PLAYER_1], [PLAYER_2], and [MAP_NAME] unchanged.
Output only the final commentary line. No headings, bullets, lists, analysis, or explanations."""

ZEROSHOT_SYSTEM_PROMPT = """You are an expert StarCraft: Brood War esports caster.
Stay faithful to the Target Context and do not add unsupported new facts, events, units, or outcomes.
Keep placeholders such as [PLAYER_1], [PLAYER_2], and [MAP_NAME] unchanged.
Output only the final commentary line. No headings, bullets, lists, analysis, or explanations."""


@dataclass
class PromptBundle:
    system_prompt: str
    user_prompt: str
    template_name: str
    messages: Optional[List[Dict[str, str]]] = None
    debug_prompt: Optional[str] = None
    prompt_examples: List[dict] = field(default_factory=list)


def get_tag_definition(tag: str) -> str:
    return TAG_DEFINITIONS.get((tag or "").strip(), "")


def format_tag_with_definition(tag: str) -> str:
    tag = (tag or "").strip()
    desc = get_tag_definition(tag)
    return f"{tag} - {desc}" if tag and desc else tag


def _normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def _length_guide(examples: List[dict]) -> str:
    lengths = [
        _word_count(ex.get("answer", "")) for ex in examples if (ex.get("answer") or "").strip()
    ]
    if not lengths:
        return ""
    lengths.sort()
    median = lengths[len(lengths) // 2]
    lo = max(3, int(round(median * 0.7)))
    hi = max(lo, int(round(median * 1.3)))
    return f"Aim for roughly {lo}-{hi} words, similar to the reference commentary length."


def prepare_icl_examples(
    tag: str,
    retrieved: List[dict],
    *,
    filter_same_tag: bool = True,
    max_examples: Optional[int] = None,
) -> List[dict]:
    if not retrieved:
        return []

    tag = (tag or "").strip()
    ordered = [ex for ex in retrieved if (ex.get("tag") or "").strip() == tag] + [
        ex for ex in retrieved if (ex.get("tag") or "").strip() != tag
    ]

    unique: List[dict] = []
    deferred: List[dict] = []
    seen_pairs = set()
    seen_answers = set()

    for ex in ordered:
        ans = _normalize_for_dedup(ex.get("answer", ""))
        ctx = _normalize_for_dedup(ex.get("context", ""))
        if not ans:
            continue
        pair = (ctx, ans)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        if ans in seen_answers:
            deferred.append(ex)
            continue
        seen_answers.add(ans)
        unique.append(ex)

    if filter_same_tag and unique:
        top1 = unique[0]
        chosen = [top1]
        remaining = unique[1:]
        if remaining:
            target_len = _word_count(top1.get("answer", ""))
            remaining.sort(
                key=lambda ex: (
                    abs(_word_count(ex.get("answer", "")) - target_len),
                    0 if (ex.get("tag") or "").strip() == tag else 1,
                )
            )
            chosen.append(remaining[0])
            rest = remaining[1:]
        else:
            rest = []
        unique = chosen + rest

    if max_examples is not None and max_examples > 0:
        if len(unique) < max_examples:
            for ex in deferred:
                if len(unique) >= max_examples:
                    break
                unique.append(ex)
        unique = unique[:max_examples]

    return unique if unique else ordered[: max_examples or None]


def _render_messages_for_debug(messages: List[Dict[str, str]]) -> str:
    parts: List[str] = []
    for m in messages:
        role = (m.get("role") or "user").upper()
        content = (m.get("content") or "").strip()
        parts.append(f"[{role}]\n{content}")
    return "\n\n".join(parts).strip()


def _example_user_block_same_tag(context: str) -> str:
    return f"[Reference Context]\n{context}\n\n[Reference Commentary]"


def _target_user_block_same_tag(tag: str, query_text: str, length_guide: str) -> str:
    lines: List[str] = []
    if tag:
        lines.append(f"[Target Intent Tag] {tag}")
        lines.append("")
    if length_guide:
        lines.append(f"[Length Guide] {length_guide}")
        lines.append("")
    lines.append("[Target Context]")
    lines.append(query_text)
    lines.append("")
    lines.append("[Final Commentary]")
    return "\n".join(lines).strip()


def format_icl_prompt_same_tag(tag: str, query_text: str, retrieved: List[dict]) -> PromptBundle:
    examples = list(retrieved or [])
    length_guide = _length_guide(examples)
    messages: List[Dict[str, str]] = [{"role": "system", "content": ICL_SAME_TAG_SYSTEM_PROMPT}]
    for ex in examples:
        messages.append(
            {"role": "user", "content": _example_user_block_same_tag(ex.get("context", ""))}
        )
        messages.append({"role": "assistant", "content": ex.get("answer", "")})
    final_user = _target_user_block_same_tag(tag, query_text, length_guide)
    messages.append({"role": "user", "content": final_user})
    return PromptBundle(
        system_prompt=ICL_SAME_TAG_SYSTEM_PROMPT,
        user_prompt=final_user,
        template_name="icl_same_tag_chat",
        messages=messages,
        debug_prompt=_render_messages_for_debug(messages),
        prompt_examples=examples,
    )


def format_icl_prompt_mixed_tag(tag: str, query_text: str, retrieved: List[dict]) -> PromptBundle:
    examples = list(retrieved or [])
    length_guide = _length_guide(examples)
    lines: List[str] = []
    lines.append(f"[Target Intent Tag] {format_tag_with_definition(tag)}")
    lines.append("")
    if length_guide:
        lines.append(f"[Length Guide] {length_guide}")
        lines.append("")
    lines.append("[Reference Examples]")
    lines.append("")
    for i, ex in enumerate(examples, 1):
        ex_tag = (ex.get("tag") or "").strip()
        lines.append(f"### Example {i}")
        if ex_tag:
            lines.append(f"Intent Tag: {format_tag_with_definition(ex_tag)}")
        lines.append("Context:")
        lines.append(ex.get("context", ""))
        lines.append("Commentary:")
        lines.append(ex.get("answer", ""))
        lines.append("")
    lines.append("[Target Context]")
    lines.append(query_text)
    lines.append("")
    lines.append("[Final Commentary]")
    user_prompt = "\n".join(lines).strip()
    return PromptBundle(
        system_prompt=ICL_MIXED_TAG_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        template_name="icl_mixed_tag",
        messages=None,
        debug_prompt=user_prompt,
        prompt_examples=examples,
    )


def format_zeroshot_prompt(tag: str, query_text: str) -> PromptBundle:
    lines: List[str] = []
    lines.append(f"[Target Intent Tag] {format_tag_with_definition(tag)}")
    lines.append("")
    lines.append("[Target Context]")
    lines.append(query_text)
    lines.append("")
    lines.append("[Final Commentary]")
    user_prompt = "\n".join(lines).strip()
    return PromptBundle(
        system_prompt=ZEROSHOT_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        template_name="zeroshot",
        messages=None,
        debug_prompt=user_prompt,
        prompt_examples=[],
    )


def build_prompt_bundle(
    *,
    prompt_mode: str,
    tag: str,
    query_text: str,
    retrieved: Optional[List[dict]] = None,
    filter_same_tag: Optional[bool] = None,
) -> PromptBundle:
    mode = (prompt_mode or "icl").strip().lower()
    if mode in {"zero-shot", "zero_shot", "zero"}:
        mode = "zeroshot"
    if mode == "zeroshot":
        return format_zeroshot_prompt(tag, query_text)
    examples = retrieved or []
    if filter_same_tag is False:
        return format_icl_prompt_mixed_tag(tag, query_text, examples)
    return format_icl_prompt_same_tag(tag, query_text, examples)
