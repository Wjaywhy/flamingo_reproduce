"""Data loading utilities for Flamingo Algorithm-1 style V3 adaptation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Tuple

import pandas as pd


def normalize_text(text: object) -> str:
    if text is None:
        return ""
    text = str(text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def load_json_list(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list: {path}")
    return data


def parse_domain_difficulty(path: Path) -> Tuple[str, str]:
    parts = path.stem.split("_")
    if len(parts) == 2:
        return parts[0], parts[1]
    return "unknown", "unknown"


def load_v3_dataset(v3_dir: Path) -> pd.DataFrame:
    rows = []
    idx = 0
    for path in sorted(v3_dir.glob("*.json")):
        domain, difficulty = parse_domain_difficulty(path)
        for item in load_json_list(path):
            idx += 1
            rows.append({
                "query_id": f"V3_{idx:05d}",
                "source_file": path.name,
                "domain": domain,
                "difficulty": difficulty,
                "component_name": item.get("component_name", ""),
                "reference_product": item.get("reference_product", ""),
                "geo": item.get("geo", ""),
                "activity_name": item.get("activity_name", ""),
                "acceptable_activity_names": json.dumps(item.get("acceptable_activity_names") or [], ensure_ascii=False),
                "preferred_activity_names": json.dumps(item.get("preferred_activity_names") or [], ensure_ascii=False),
                "activity_relevance": json.dumps(item.get("activity_relevance") or {}, ensure_ascii=False),
            })
    if not rows:
        raise RuntimeError(f"No V3 json files found under {v3_dir}")
    return pd.DataFrame(rows)


def load_ecoinvent_candidates(path: Path) -> pd.DataFrame:
    data = load_json_list(path)
    rows = []
    seen = set()
    for item in data:
        product = str(item.get("product_name", "")).strip()
        activity = str(item.get("activity_name", "")).strip()
        area = str(item.get("area", "")).strip()
        cid = str(item.get("candidate_id", f"EC_{len(rows)+1:06d}"))
        if not product or not activity:
            continue
        key = (normalize_text(product), normalize_text(area), normalize_text(activity))
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            "candidate_id": cid,
            "product_name": product,
            "area": area,
            "activity_name": activity,
            "process_text": f"{product} [SEP] {activity}",
            "source": "ecoinvent_process_rows",
        })
    if not rows:
        raise RuntimeError(f"No process rows loaded from {path}")
    return pd.DataFrame(rows)


def build_v3_candidate_rows(v3_df: pd.DataFrame) -> pd.DataFrame:
    """Small debugging candidate pool built only from V3 labels."""
    rows = []
    seen = set()
    for _, row in v3_df.iterrows():
        product = str(row.get("reference_product", "")).strip()
        activities = {str(row.get("activity_name", "")).strip()}
        for col in ["acceptable_activity_names", "preferred_activity_names"]:
            try:
                vals = json.loads(row.get(col, "[]"))
            except Exception:
                vals = []
            for v in vals:
                if isinstance(v, str) and v.strip():
                    activities.add(v.strip())
        for activity in activities:
            if not product or not activity:
                continue
            key = (normalize_text(product), normalize_text(activity))
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "candidate_id": f"V3C_{len(rows)+1:06d}",
                "product_name": product,
                "area": "",
                "activity_name": activity,
                "process_text": f"{product} [SEP] {activity}",
                "source": "v3_labels",
            })
    return pd.DataFrame(rows)


def unique_products(candidates: pd.DataFrame) -> pd.DataFrame:
    products = sorted({str(x).strip() for x in candidates["product_name"].tolist() if str(x).strip()})
    return pd.DataFrame({
        "product_id": [f"P{i+1:06d}" for i in range(len(products))],
        "product_name": products,
    })
