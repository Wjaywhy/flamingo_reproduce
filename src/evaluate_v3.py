"""Hit@K / MRR metrics for V3 process-row rankings.

This follows the evaluation_metrics.md idea:
- strict: product == GT product and activity == GT activity_name
- acceptable: product == GT product and activity in acceptable_activity_names
- preferred_mrr: reciprocal rank of the first preferred activity
"""

from __future__ import annotations

import json
from typing import List, Optional, Set

import pandas as pd

from src.v3_data import normalize_text


def _json_list(text) -> List[str]:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return []
    if isinstance(text, list):
        return [str(x) for x in text]
    try:
        val = json.loads(text)
        if isinstance(val, list):
            return [str(x) for x in val]
    except Exception:
        pass
    return []


def _rank_of_first(pred_rows: pd.DataFrame, gt_product: str, valid_activities: Set[str]) -> Optional[int]:
    gt_product_n = normalize_text(gt_product)
    valid_activities_n = {normalize_text(x) for x in valid_activities if normalize_text(x)}
    if not gt_product_n or not valid_activities_n:
        return None
    for _, r in pred_rows.sort_values("rank").iterrows():
        if normalize_text(r.get("candidate_product", "")) != gt_product_n:
            continue
        if normalize_text(r.get("candidate_activity", "")) in valid_activities_n:
            return int(r["rank"])
    return None


def _hit(rank: Optional[int], k: int) -> int:
    return int(rank is not None and rank <= k)


def _rr(rank: Optional[int]) -> float:
    return 0.0 if rank is None else 1.0 / rank


def evaluate_predictions(v3_df: pd.DataFrame, predictions: pd.DataFrame, ks=(1, 5, 10, 20)):
    pred_groups = {qid: g.sort_values("rank") for qid, g in predictions.groupby("query_id")}
    rows = []
    for _, sample in v3_df.iterrows():
        qid = sample["query_id"]
        preds = pred_groups.get(qid, pd.DataFrame(columns=predictions.columns))
        gt_product = sample.get("reference_product", "")
        gt_activity = sample.get("activity_name", "")
        acceptable = set(_json_list(sample.get("acceptable_activity_names", "[]")))
        preferred = set(_json_list(sample.get("preferred_activity_names", "[]")))
        if gt_activity:
            acceptable.add(str(gt_activity))
        if not preferred and gt_activity:
            preferred.add(str(gt_activity))

        strict_rank = _rank_of_first(preds, gt_product, {gt_activity})
        acceptable_rank = _rank_of_first(preds, gt_product, acceptable)
        preferred_rank = _rank_of_first(preds, gt_product, preferred)
        out = {
            "query_id": qid,
            "domain": sample.get("domain", ""),
            "difficulty": sample.get("difficulty", ""),
            "component_name": sample.get("component_name", ""),
            "gt_reference_product": gt_product,
            "gt_activity_name": gt_activity,
            "strict_rank": strict_rank,
            "acceptable_rank": acceptable_rank,
            "preferred_rank": preferred_rank,
            "preferred_rr": _rr(preferred_rank),
            "acceptable_rr": _rr(acceptable_rank),
        }
        for k in ks:
            out[f"strict_hit@{k}"] = _hit(strict_rank, k)
            out[f"acceptable_hit@{k}"] = _hit(acceptable_rank, k)
            out[f"preferred_hit@{k}"] = _hit(preferred_rank, k)
        rows.append(out)
    per_case = pd.DataFrame(rows)
    summary = {}
    for k in ks:
        summary[f"strict_hit@{k}"] = float(per_case[f"strict_hit@{k}"].mean())
        summary[f"acceptable_hit@{k}"] = float(per_case[f"acceptable_hit@{k}"].mean())
        summary[f"preferred_hit@{k}"] = float(per_case[f"preferred_hit@{k}"].mean())
    summary["preferred_mrr"] = float(per_case["preferred_rr"].mean())
    summary["acceptable_mrr"] = float(per_case["acceptable_rr"].mean())
    summary["n_samples"] = int(len(per_case))
    return summary, per_case


def product_recall(v3_df: pd.DataFrame, product_predictions: pd.DataFrame, ks=(1, 5, 10, 20)):
    pred_groups = {qid: g.sort_values("rank") for qid, g in product_predictions.groupby("query_id")}
    rows = []
    for _, sample in v3_df.iterrows():
        qid = sample["query_id"]
        gt = normalize_text(sample.get("reference_product", ""))
        preds = pred_groups.get(qid, pd.DataFrame(columns=product_predictions.columns))
        rank = None
        for _, r in preds.iterrows():
            if normalize_text(r.get("candidate_product", "")) == gt:
                rank = int(r["rank"])
                break
        out = {"query_id": qid, "product_rank": rank}
        for k in ks:
            out[f"recall@{k}"] = _hit(rank, k)
        rows.append(out)
    per_case = pd.DataFrame(rows)
    summary = {f"recall@{k}": float(per_case[f"recall@{k}"].mean()) for k in ks}
    summary["n_samples"] = int(len(per_case))
    return summary, per_case
