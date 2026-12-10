from __future__ import annotations

from typing import Any, Dict, List, Optional

from caster_commentary.experiments.settings import RunConfig


def summarize_generation_integrity(rows: List[Dict[str, Any]], config: RunConfig) -> Dict[str, Any]:
    total = len(rows)
    min_chars = int(getattr(config.generation, "openrouter_min_valid_chars", 8) or 8)
    min_words = int(getattr(config.generation, "openrouter_min_valid_words", 2) or 2)

    def _is_too_short(text: str) -> bool:
        text = (text or "").strip()
        if not text:
            return False
        word_count = len(text.split())
        return len(text) < min_chars or word_count < min_words

    empty_generated = 0
    short_generated = 0
    raw_missing = 0
    reasoning_only_raw = 0
    generation_errors = 0
    finish_length = 0

    for row in rows:
        gen = row.get("generated_commentary")
        raw = row.get("raw_generation")
        err = row.get("generation_error")
        finish_reason = row.get("generation_finish_reason")

        gen_text = (gen or "").strip() if isinstance(gen, str) else ""
        raw_text = (raw or "").strip() if isinstance(raw, str) else ""

        if not gen_text:
            empty_generated += 1
        elif _is_too_short(gen_text):
            short_generated += 1

        if raw is None or (isinstance(raw, str) and not raw.strip()):
            raw_missing += 1
        elif raw_text.startswith("[reasoning_only]"):
            reasoning_only_raw += 1

        if err:
            generation_errors += 1
        if finish_reason == "length":
            finish_length += 1

    invalid_final = empty_generated + short_generated

    def _rate(x: int) -> float:
        return float(x) / float(total) if total > 0 else 0.0

    return {
        "total_rows": int(total),
        "checks": {
            "min_valid_chars": min_chars,
            "min_valid_words": min_words,
        },
        "counts": {
            "empty_generated_commentary": int(empty_generated),
            "too_short_generated_commentary": int(short_generated),
            "invalid_final_generation": int(invalid_final),
            "missing_raw_generation": int(raw_missing),
            "reasoning_only_raw_generation": int(reasoning_only_raw),
            "rows_with_generation_error": int(generation_errors),
            "finish_reason_length": int(finish_length),
        },
        "rates": {
            "empty_generated_commentary": _rate(empty_generated),
            "too_short_generated_commentary": _rate(short_generated),
            "invalid_final_generation": _rate(invalid_final),
            "missing_raw_generation": _rate(raw_missing),
            "reasoning_only_raw_generation": _rate(reasoning_only_raw),
            "rows_with_generation_error": _rate(generation_errors),
            "finish_reason_length": _rate(finish_length),
        },
    }


def compare_tag_filters(
    *,
    on_retrieval: Optional[Dict[str, Any]],
    off_retrieval: Optional[Dict[str, Any]],
    on_generation: Optional[Dict[str, Any]],
    off_generation: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute small, human-friendly deltas (ON - OFF)."""

    def _is_metric_blob(x: Any) -> bool:
        return isinstance(x, dict) and any(
            k in x for k in ("mean_top1", "mean", "mean_best@k", "mean_mean@k")
        )

    def _delta_fields(
        a: Dict[str, Any], b: Dict[str, Any], fields: List[str]
    ) -> Dict[str, Optional[float]]:
        out: Dict[str, Optional[float]] = {}
        for f in fields:
            av = a.get(f)
            bv = b.get(f)
            if isinstance(av, (int, float)) and isinstance(bv, (int, float)):
                out[f] = float(av) - float(bv)
            else:
                out[f] = None
        return out

    delta: Dict[str, Any] = {}

    if on_retrieval and off_retrieval:
        out_r: Dict[str, Any] = {"pairings": {}}
        on_pairings = on_retrieval.get("pairings", {})
        off_pairings = off_retrieval.get("pairings", {})
        for pairing_name in sorted(set(on_pairings.keys()) | set(off_pairings.keys())):
            on_p = on_pairings.get(pairing_name, {})
            off_p = off_pairings.get(pairing_name, {})

            pairing_delta: Dict[str, Any] = {}
            metric_keys = sorted(
                {
                    k
                    for k in set(on_p.keys()) | set(off_p.keys())
                    if (not k.endswith("_by_tag")) and k not in {"n_pairs"}
                }
            )

            for mk in metric_keys:
                a = on_p.get(mk)
                b = off_p.get(mk)
                if not (_is_metric_blob(a) and _is_metric_blob(b)):
                    continue

                mk_delta: Dict[str, Any] = {}
                mk_delta["overall"] = _delta_fields(
                    a, b, ["mean_top1", "mean_best@k", "mean_mean@k"]
                )

                a_bt = on_p.get(f"{mk}_by_tag")
                b_bt = off_p.get(f"{mk}_by_tag")
                if isinstance(a_bt, dict) and isinstance(b_bt, dict):
                    tags = sorted(set(a_bt.keys()) | set(b_bt.keys()))
                    mk_delta["by_tag"] = {
                        t: _delta_fields(
                            a_bt.get(t, {}) if isinstance(a_bt.get(t, {}), dict) else {},
                            b_bt.get(t, {}) if isinstance(b_bt.get(t, {}), dict) else {},
                            ["mean_top1", "mean_best@k", "mean_mean@k"],
                        )
                        for t in tags
                    }

                pairing_delta[mk] = mk_delta

            if pairing_delta:
                out_r["pairings"][pairing_name] = pairing_delta

        delta["retrieval"] = out_r

    if on_generation and off_generation:
        out_g: Dict[str, Any] = {"pairings": {}}
        on_pairings = on_generation.get("pairings", {})
        off_pairings = off_generation.get("pairings", {})
        for pairing_name in sorted(set(on_pairings.keys()) | set(off_pairings.keys())):
            on_p = on_pairings.get(pairing_name, {})
            off_p = off_pairings.get(pairing_name, {})

            pairing_delta: Dict[str, Any] = {}
            metric_keys = sorted(
                {
                    k
                    for k in set(on_p.keys()) | set(off_p.keys())
                    if (not k.endswith("_by_tag")) and k not in {"n_pairs"}
                }
            )

            for mk in metric_keys:
                a = on_p.get(mk)
                b = off_p.get(mk)
                if not (_is_metric_blob(a) and _is_metric_blob(b)):
                    continue

                mk_delta: Dict[str, Any] = {}
                mk_delta["overall"] = _delta_fields(a, b, ["mean"])

                a_bt = on_p.get(f"{mk}_by_tag")
                b_bt = off_p.get(f"{mk}_by_tag")
                if isinstance(a_bt, dict) and isinstance(b_bt, dict):
                    tags = sorted(set(a_bt.keys()) | set(b_bt.keys()))
                    mk_delta["by_tag"] = {
                        t: _delta_fields(
                            a_bt.get(t, {}) if isinstance(a_bt.get(t, {}), dict) else {},
                            b_bt.get(t, {}) if isinstance(b_bt.get(t, {}), dict) else {},
                            ["mean"],
                        )
                        for t in tags
                    }

                pairing_delta[mk] = mk_delta

            if pairing_delta:
                out_g["pairings"][pairing_name] = pairing_delta

        delta["generation"] = out_g

    return delta
