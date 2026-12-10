"""Per-query, per-tag and aggregate commentary metrics."""
from __future__ import annotations

import gc
import logging
import math
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

from caster_commentary.experiments.settings import EvalConfig

logger = logging.getLogger(__name__)

_BERTSCORE_OUTPUT_KEY = "bertscore_f1"
_METRIC_TOKEN_RE = re.compile(r"\[[^\]]+\]|[A-Za-z0-9_']+")


def release_gpu_memory_after_eval() -> None:
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass
    gc.collect()


def safe_text(x) -> str:
    return x.strip() if isinstance(x, str) else ""


def normalize_text(text: str, lowercase: bool = False, normalize_whitespace: bool = True) -> str:
    text = safe_text(text)
    if normalize_whitespace:
        text = re.sub(r"\s+", " ", text)
    if lowercase:
        text = text.lower()
    return text


def compute_bleu4(cands: List[str], refs: List[str]) -> List[float]:
    import sacrebleu

    scores = []
    for c, r in zip(cands, refs):
        if not c or not r:
            scores.append(float("nan"))
            continue
        s = sacrebleu.sentence_bleu(c, [r], smooth_method="exp").score
        scores.append(float(s))
    return scores


def compute_rougeL(cands: List[str], refs: List[str]) -> List[float]:
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return [
        scorer.score(ref, cand)["rougeL"].fmeasure * 100 if ref and cand else math.nan
        for cand, ref in zip(cands, refs)
    ]


def _tokenize_for_text_metric(text: str) -> List[str]:
    norm = normalize_text(text, lowercase=True, normalize_whitespace=True)
    toks = _METRIC_TOKEN_RE.findall(norm)
    return toks if toks else norm.split()


def compute_meteor(cands: List[str], refs: List[str]) -> List[float]:
    from nltk.translate.meteor_score import meteor_score

    scores: List[float] = []
    for c, r in zip(cands, refs):
        if not c or not r:
            scores.append(float("nan"))
            continue
        try:
            score = meteor_score([_tokenize_for_text_metric(r)], _tokenize_for_text_metric(c))
        except LookupError as error:
            raise RuntimeError(
                "METEOR requires WordNet. Run python -m nltk.downloader wordnet."
            ) from error
        scores.append(float(score))
    return scores


class ManagedBERTScorer:
    def __init__(self, config: EvalConfig):
        from bert_score import BERTScorer

        device = config.bertscore_device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        kwargs: Dict[str, Any] = {
            "batch_size": config.bertscore_batch_size,
            "device": device,
            "lang": config.bertscore_lang,
            "rescale_with_baseline": config.bertscore_rescale_baseline,
        }
        if config.bertscore_model_type:
            kwargs["model_type"] = config.bertscore_model_type

        self.device = device
        self.batch_size = config.bertscore_batch_size
        self.max_length = config.bertscore_max_length
        self.scorer = BERTScorer(**kwargs)
        self._apply_tokenizer_max_length(self.max_length)

    def _apply_tokenizer_max_length(self, max_length: Optional[int]) -> None:
        if max_length is None:
            return
        tokenizer = getattr(self.scorer, "_tokenizer", None)
        if tokenizer is None:
            return
        tokenizer.model_max_length = int(max_length)
        if hasattr(tokenizer, "max_len"):
            try:
                tokenizer.max_len = int(max_length)
            except Exception:
                pass
        try:
            tokenizer.init_kwargs["model_max_length"] = int(max_length)
        except Exception:
            pass

    def score(self, cands: List[str], refs: List[str]) -> List[float]:
        _, _, f1 = self.scorer.score(cands, refs, batch_size=self.batch_size)
        return f1.detach().cpu().numpy().tolist()

    def release(self) -> None:
        scorer = getattr(self, "scorer", None)
        if scorer is None:
            return
        model = getattr(scorer, "_model", None)
        if model is not None:
            try:
                model.to("cpu")
            except Exception:
                pass
        for attr in ("_model", "_tokenizer", "_idf_dict", "_baseline_vals"):
            if hasattr(scorer, attr):
                try:
                    setattr(scorer, attr, None)
                except Exception:
                    pass
        self.scorer = None


def build_retrieval_pairs(
    data: List[Dict[str, Any]],
    gold_key: str,
    cand_key: str,
    *,
    lowercase: bool = False,
    normalize_whitespace: bool = True,
) -> Tuple[List[str], List[str], List[int], List[int]]:
    cands, refs, qids, ranks = [], [], [], []
    for qi, row in enumerate(data):
        gold = normalize_text(row.get(gold_key, ""), lowercase, normalize_whitespace)
        if not gold:
            continue
        retrieved = row.get("retrieved", [])
        for rk, seg in enumerate(retrieved):
            cand = normalize_text(seg.get(cand_key, ""), lowercase, normalize_whitespace)
            if not cand:
                continue
            cands.append(cand)
            refs.append(gold)
            qids.append(qi)
            ranks.append(rk)
    return cands, refs, qids, ranks


def build_generation_pairs(
    data: List[Dict[str, Any]],
    gold_key: str,
    pred_key: str,
    *,
    lowercase: bool = False,
    normalize_whitespace: bool = True,
) -> Tuple[List[str], List[str], List[int], List[int]]:
    cands, refs, qids, ranks = [], [], [], []
    for qi, row in enumerate(data):
        gold = normalize_text(row.get(gold_key, ""), lowercase, normalize_whitespace)
        pred = normalize_text(row.get(pred_key, ""), lowercase, normalize_whitespace)
        if not gold or not pred:
            continue
        cands.append(pred)
        refs.append(gold)
        qids.append(qi)
        ranks.append(0)
    return cands, refs, qids, ranks


def aggregate_scores(
    scores: List[float],
    qids: List[int],
    ranks: List[int],
    n_queries: int,
) -> Dict[str, float]:
    top1 = [None] * n_queries
    best = [None] * n_queries
    ssum = [0.0] * n_queries
    cnt = [0] * n_queries

    for sc, qi, rk in zip(scores, qids, ranks):
        if sc is None or (isinstance(sc, float) and math.isnan(sc)):
            continue
        if rk == 0 and top1[qi] is None:
            top1[qi] = sc
        if best[qi] is None or sc > best[qi]:
            best[qi] = sc
        ssum[qi] += sc
        cnt[qi] += 1

    def mean_of(lst):
        vals = [x for x in lst if x is not None]
        return sum(vals) / max(len(vals), 1)

    mean_top1 = mean_of(top1)
    mean_best = mean_of(best)
    mean_mean = mean_of([ssum[i] / cnt[i] if cnt[i] > 0 else None for i in range(n_queries)])

    return {
        "mean_top1": float(mean_top1),
        "mean_best@k": float(mean_best),
        "mean_mean@k": float(mean_mean),
        "valid_queries_top1": int(sum(x is not None for x in top1)),
        "valid_queries_best@k": int(sum(x is not None for x in best)),
        "valid_queries_mean@k": int(sum(cnt_i > 0 for cnt_i in cnt)),
    }


def aggregate_scores_for_tag(
    *,
    scores: List[float],
    qids: List[int],
    ranks: List[int],
    query_tags: List[str],
    tag: str,
) -> Dict[str, float]:
    """Same as aggregate_scores(), but restricted to queries whose tag==tag."""
    group_qids = [i for i, t in enumerate(query_tags) if t == tag]
    group_n_queries = len(group_qids)
    group_set = set(group_qids)

    top1: Dict[int, float] = {}
    best: Dict[int, float] = {}
    ssum: Dict[int, float] = {}
    cnt: Dict[int, int] = {}

    for sc, qi, rk in zip(scores, qids, ranks):
        if qi not in group_set:
            continue
        if sc is None or (isinstance(sc, float) and math.isnan(sc)):
            continue
        if rk == 0 and qi not in top1:
            top1[qi] = float(sc)
        prev_best = best.get(qi)
        if prev_best is None or sc > prev_best:
            best[qi] = float(sc)
        ssum[qi] = ssum.get(qi, 0.0) + float(sc)
        cnt[qi] = cnt.get(qi, 0) + 1

    def mean_of(vals: List[float]) -> float:
        return sum(vals) / max(len(vals), 1)

    top1_vals = list(top1.values())
    best_vals = list(best.values())
    mean_vals = [ssum[i] / cnt[i] for i in cnt.keys() if cnt.get(i, 0) > 0]

    return {
        "n_queries": int(group_n_queries),
        "mean_top1": float(mean_of(top1_vals)),
        "mean_best@k": float(mean_of(best_vals)),
        "mean_mean@k": float(mean_of(mean_vals)),
        "valid_queries_top1": int(len(top1_vals)),
        "valid_queries_best@k": int(len(best_vals)),
        "valid_queries_mean@k": int(len(mean_vals)),
    }


def aggregate_generation_scores(
    scores: List[float], qids: List[int], n_queries: int
) -> Dict[str, float]:
    valid_per_query: List[Optional[float]] = [None] * n_queries
    for sc, qi in zip(scores, qids):
        if sc is None or (isinstance(sc, float) and math.isnan(sc)):
            continue
        valid_per_query[qi] = sc

    vals = [x for x in valid_per_query if x is not None]
    mean_val = sum(vals) / max(len(vals), 1)
    return {
        "mean": float(mean_val),
        "mean_top1": float(mean_val),
        "mean_best@1": float(mean_val),
        "mean_mean@1": float(mean_val),
        "valid_queries": int(len(vals)),
        "valid_queries_top1": int(len(vals)),
        "valid_queries_best@1": int(len(vals)),
        "valid_queries_mean@1": int(len(vals)),
    }


def aggregate_generation_scores_for_tag(
    *,
    scores: List[float],
    qids: List[int],
    query_tags: List[str],
    tag: str,
) -> Dict[str, float]:
    group_qids = [i for i, t in enumerate(query_tags) if t == tag]
    group_n_queries = len(group_qids)
    group_set = set(group_qids)

    vals: List[float] = []
    for sc, qi in zip(scores, qids):
        if qi not in group_set:
            continue
        if sc is None or (isinstance(sc, float) and math.isnan(sc)):
            continue
        vals.append(float(sc))

    mean_val = sum(vals) / max(len(vals), 1)
    return {
        "n_queries": int(group_n_queries),
        "mean": float(mean_val),
        "mean_top1": float(mean_val),
        "mean_best@1": float(mean_val),
        "mean_mean@1": float(mean_val),
        "valid_queries": int(len(vals)),
        "valid_queries_top1": int(len(vals)),
        "valid_queries_best@1": int(len(vals)),
        "valid_queries_mean@1": int(len(vals)),
    }


def default_retrieval_pairings() -> List[Tuple[str, str]]:
    return [
        ("gold_commentary", "commentary"),
        ("gold_refined_commentary", "refined_commentary"),
    ]


def default_generation_pairings(data: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    pairings: List[Tuple[str, str]] = []
    if any(safe_text(row.get("gold_refined_commentary", "")) for row in data):
        pairings.append(("gold_refined_commentary", "generated_commentary"))
    if any(safe_text(row.get("gold_commentary", "")) for row in data):
        pairings.append(("gold_commentary", "generated_commentary"))
    return pairings


def _compute_metric_bundle(
    cands: List[str],
    refs: List[str],
    config: EvalConfig,
    bertscore_scorer: Optional[ManagedBERTScorer] = None,
    bertscore_init_error: Optional[str] = None,
) -> Dict[str, List[float] | Dict[str, str]]:
    out: Dict[str, List[float] | Dict[str, str]] = {}
    metrics = set(config.metrics)

    if "bleu4" in metrics:
        out["bleu4"] = compute_bleu4(cands, refs)
    if "meteor" in metrics:
        out["meteor"] = compute_meteor(cands, refs)
    if "rougeL" in metrics:
        out["rougeL"] = compute_rougeL(cands, refs)
    if "bertscore" in metrics:
        if bertscore_init_error:
            out[_BERTSCORE_OUTPUT_KEY] = {"error": bertscore_init_error}
        else:
            try:
                logger.info(
                    "Computing BERTScore on %d pairs (batch=%d, device=%s, max_length=%s)...",
                    len(cands),
                    int(config.bertscore_batch_size),
                    config.bertscore_device,
                    config.bertscore_max_length,
                )
                t0 = time.perf_counter()
                scorer = bertscore_scorer or ManagedBERTScorer(config)
                bs = scorer.score(cands, refs)
                out[_BERTSCORE_OUTPUT_KEY] = [float(x) for x in bs]
                logger.info("BERTScore finished in %.1fs", time.perf_counter() - t0)
            except Exception as e:
                out[_BERTSCORE_OUTPUT_KEY] = {"error": str(e)}
    return out


def evaluate_retrieval_dump(data: List[Dict[str, Any]], config: EvalConfig) -> Dict[str, Any]:
    bertscore_scorer: Optional[ManagedBERTScorer] = None
    bertscore_init_error: Optional[str] = None
    try:
        n_queries = len(data)
        query_tags = [safe_text(row.get("tag", "")) for row in data]
        tag_counts: Dict[str, int] = {}
        for t in query_tags:
            if not t:
                continue
            tag_counts[t] = tag_counts.get(t, 0) + 1
        tags_sorted = sorted(tag_counts.keys())

        summary = {
            "mode": "retrieval",
            "n_queries": n_queries,
            "tags": tags_sorted,
            "tag_counts": tag_counts,
            "pairings": {},
            "metrics": config.metrics,
            "config": {
                "bertscore": {
                    "lang": config.bertscore_lang,
                    "model_type": config.bertscore_model_type,
                    "batch": config.bertscore_batch_size,
                    "rescale_baseline": config.bertscore_rescale_baseline,
                    "device": config.bertscore_device,
                    "max_length": config.bertscore_max_length,
                },
            },
        }

        if "bertscore" in set(config.metrics):
            try:
                bertscore_scorer = ManagedBERTScorer(config)
            except Exception as e:
                bertscore_init_error = str(e)
                bertscore_scorer = None

        for gold_key, cand_key in default_retrieval_pairings():
            pairing_name = f"{gold_key}__{cand_key}"
            cands, refs, qids, ranks = build_retrieval_pairs(
                data,
                gold_key,
                cand_key,
                lowercase=config.lowercase,
                normalize_whitespace=config.normalize_whitespace,
            )

            pairing_out: Dict[str, Any] = {"n_pairs": len(cands)}
            if len(cands) == 0:
                summary["pairings"][pairing_name] = pairing_out
                continue

            metric_bundle = _compute_metric_bundle(
                cands,
                refs,
                config,
                bertscore_scorer=bertscore_scorer,
                bertscore_init_error=bertscore_init_error,
            )
            for metric_name, values in metric_bundle.items():
                if isinstance(values, dict):
                    pairing_out[metric_name] = values
                    continue

                overall = aggregate_scores(values, qids, ranks, n_queries)
                by_tag: Dict[str, Any] = {}
                for tag in tags_sorted:
                    by_tag[tag] = aggregate_scores_for_tag(
                        scores=values,
                        qids=qids,
                        ranks=ranks,
                        query_tags=query_tags,
                        tag=tag,
                    )

                pairing_out[metric_name] = overall
                pairing_out[f"{metric_name}_by_tag"] = by_tag

            summary["pairings"][pairing_name] = pairing_out

        return summary
    finally:
        if bertscore_scorer is not None:
            try:
                bertscore_scorer.release()
            except Exception:
                pass
            bertscore_scorer = None
        release_gpu_memory_after_eval()


def evaluate_generation_rows(
    data: List[Dict[str, Any]], config: EvalConfig
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    bertscore_scorer: Optional[ManagedBERTScorer] = None
    bertscore_init_error: Optional[str] = None
    try:
        n_queries = len(data)
        query_tags = [safe_text(row.get("tag", "")) for row in data]
        tag_counts: Dict[str, int] = {}
        for t in query_tags:
            if not t:
                continue
            tag_counts[t] = tag_counts.get(t, 0) + 1
        tags_sorted = sorted(tag_counts.keys())

        pairings = default_generation_pairings(data)
        scored_rows = [dict(row) for row in data]
        for row in scored_rows:
            row["metrics"] = {}

        summary = {
            "mode": "generation",
            "n_queries": n_queries,
            "tags": tags_sorted,
            "tag_counts": tag_counts,
            "pairings": {},
            "metrics": config.metrics,
            "config": {
                "bertscore": {
                    "lang": config.bertscore_lang,
                    "model_type": config.bertscore_model_type,
                    "batch": config.bertscore_batch_size,
                    "rescale_baseline": config.bertscore_rescale_baseline,
                    "device": config.bertscore_device,
                    "max_length": config.bertscore_max_length,
                },
            },
        }

        if "bertscore" in set(config.metrics):
            try:
                bertscore_scorer = ManagedBERTScorer(config)
            except Exception as e:
                bertscore_init_error = str(e)
                bertscore_scorer = None

        for gold_key, pred_key in pairings:
            pairing_name = f"{gold_key}__{pred_key}"
            cands, refs, qids, ranks = build_generation_pairs(
                scored_rows,
                gold_key,
                pred_key,
                lowercase=config.lowercase,
                normalize_whitespace=config.normalize_whitespace,
            )
            pairing_out: Dict[str, Any] = {"n_pairs": len(cands)}

            if len(cands) == 0:
                summary["pairings"][pairing_name] = pairing_out
                continue

            metric_bundle = _compute_metric_bundle(
                cands,
                refs,
                config,
                bertscore_scorer=bertscore_scorer,
                bertscore_init_error=bertscore_init_error,
            )

            for metric_name, values in metric_bundle.items():
                if isinstance(values, dict):
                    pairing_out[metric_name] = values
                    continue
                overall = aggregate_generation_scores(values, qids, n_queries)
                by_tag: Dict[str, Any] = {}
                for tag in tags_sorted:
                    by_tag[tag] = aggregate_generation_scores_for_tag(
                        scores=values,
                        qids=qids,
                        query_tags=query_tags,
                        tag=tag,
                    )
                pairing_out[metric_name] = overall
                pairing_out[f"{metric_name}_by_tag"] = by_tag
                for score, qi in zip(values, qids):
                    scored_rows[qi]["metrics"].setdefault(pairing_name, {})[metric_name] = (
                        None
                        if (score is None or (isinstance(score, float) and math.isnan(score)))
                        else float(score)
                    )

            summary["pairings"][pairing_name] = pairing_out
        return summary, scored_rows
    finally:
        if bertscore_scorer is not None:
            try:
                bertscore_scorer.release()
            except Exception:
                pass
            bertscore_scorer = None
        release_gpu_memory_after_eval()
