"""Strict Flamingo Algorithm-1 style adaptation for V3.

Original Flamingo Algorithm 1:
  1) predict query HS code
  2) semantic-match query to best EIF
  3) predict matched EIF HS code
  4) reject if HS codes mismatch
  5) reject if cosine score below threshold

V3 adaptation:
  - query text = component_name
  - EIF candidate = one ecoinvent process row: reference_product + activity_name
  - intermediate code replacing HS code = reference_product
  - candidate EIF code is taken from candidate row metadata: candidate product_name

This file intentionally does NOT train a two-stage adapter/reranker. It keeps the
Flamingo structure: semantic retrieval + intermediate-code filter.
"""

from __future__ import annotations

import pandas as pd
from tqdm import tqdm

from src.embedding_utils import TextEncoder, topk
from src.v3_data import normalize_text


def run_direct_process_retrieval(
    v3_df: pd.DataFrame,
    candidates: pd.DataFrame,
    model_name: str,
    embedder_mode: str,
    topk_outputs: int = 20,
):
    """SBERT baseline: query directly retrieves process rows with no intermediate filter."""
    all_texts = v3_df["component_name"].fillna("").astype(str).tolist() + candidates["process_text"].fillna("").astype(str).tolist()
    encoder = TextEncoder(model_name=model_name, mode=embedder_mode).fit(all_texts)
    candidate_embeddings = encoder.encode(candidates["process_text"].fillna("").astype(str).tolist())

    rows = []
    for _, sample in tqdm(v3_df.iterrows(), total=len(v3_df), desc="SBERT direct process retrieval"):
        qid = sample["query_id"]
        query = str(sample.get("component_name", ""))
        q_emb = encoder.encode([query])
        for rank, res in enumerate(topk(q_emb, candidate_embeddings, topk_outputs), start=1):
            cand = candidates.iloc[res.index]
            rows.append({
                "query_id": qid,
                "component_name": query,
                "rank": rank,
                "candidate_id": cand["candidate_id"],
                "candidate_product": cand["product_name"],
                "candidate_activity": cand["activity_name"],
                "candidate_text": cand["process_text"],
                "score": res.score,
                "method": "sbert_direct_process_retrieval",
            })
    return pd.DataFrame(rows)


def run_flamingo_algorithm1_v3(
    v3_df: pd.DataFrame,
    candidates: pd.DataFrame,
    products: pd.DataFrame,
    model_name: str,
    embedder_mode: str,
    topk_outputs: int = 20,
    retrieve_pool_size: int = 200,
    cosine_threshold: float = 0.0,
):
    """Flamingo Algorithm-1 migration to V3.

    For each query:
      1. Predict query intermediate code by retrieving Top-1 reference_product.
      2. Retrieve process rows globally by semantic similarity.
      3. For each retrieved row, compare query predicted product with row product.
      4. Keep only rows with matching product and score >= threshold.

    Returns:
      product_predictions: Top product predictions for Stage1/diagnostic recall.
      kept_predictions: ranked process rows after Flamingo-style filtering.
      audit_predictions: both kept and rejected rows with rejection reasons.
    """
    all_texts = (
        v3_df["component_name"].fillna("").astype(str).tolist()
        + products["product_name"].fillna("").astype(str).tolist()
        + candidates["process_text"].fillna("").astype(str).tolist()
    )
    encoder = TextEncoder(model_name=model_name, mode=embedder_mode).fit(all_texts)

    product_texts = products["product_name"].fillna("").astype(str).tolist()
    product_embeddings = encoder.encode(product_texts)
    process_texts = candidates["process_text"].fillna("").astype(str).tolist()
    process_embeddings = encoder.encode(process_texts)

    product_rows = []
    kept_rows = []
    audit_rows = []

    for _, sample in tqdm(v3_df.iterrows(), total=len(v3_df), desc="Flamingo Algorithm1 V3"):
        qid = sample["query_id"]
        query = str(sample.get("component_name", ""))
        q_emb = encoder.encode([query])

        # M_H(q, H): predict query code. Here H is the set of reference_products.
        product_ranked = topk(q_emb, product_embeddings, min(20, len(products)))
        query_pred_product = products.iloc[product_ranked[0].index]["product_name"] if product_ranked else ""
        query_pred_product_norm = normalize_text(query_pred_product)
        for rank, res in enumerate(product_ranked, start=1):
            prod = products.iloc[res.index]["product_name"]
            product_rows.append({
                "query_id": qid,
                "component_name": query,
                "rank": rank,
                "candidate_product": prod,
                "score": res.score,
                "method": "M_H_query_reference_product",
            })

        # M_E(q, E): semantic retrieval over the full EIF/process database.
        pool = topk(q_emb, process_embeddings, min(retrieve_pool_size, len(candidates)))
        out_rank = 0
        for raw_rank, res in enumerate(pool, start=1):
            cand = candidates.iloc[res.index]
            candidate_product = str(cand["product_name"])
            candidate_product_norm = normalize_text(candidate_product)

            reason = "kept"
            if query_pred_product_norm != candidate_product_norm:
                reason = "reference_product_mismatch"
            elif res.score < cosine_threshold:
                reason = "below_cosine_threshold"

            audit_item = {
                "query_id": qid,
                "component_name": query,
                "raw_retrieval_rank": raw_rank,
                "query_pred_product": query_pred_product,
                "candidate_id": cand["candidate_id"],
                "candidate_product": candidate_product,
                "candidate_activity": cand["activity_name"],
                "candidate_text": cand["process_text"],
                "score": res.score,
                "decision": reason,
                "method": "flamingo_algorithm1_v3_audit",
            }
            audit_rows.append(audit_item)

            if reason != "kept":
                continue
            out_rank += 1
            kept_rows.append({
                "query_id": qid,
                "component_name": query,
                "rank": out_rank,
                "raw_retrieval_rank": raw_rank,
                "query_pred_product": query_pred_product,
                "candidate_id": cand["candidate_id"],
                "candidate_product": candidate_product,
                "candidate_activity": cand["activity_name"],
                "candidate_text": cand["process_text"],
                "score": res.score,
                "method": "flamingo_algorithm1_v3",
            })
            if out_rank >= topk_outputs:
                # Keep audit concise: once output list is full, no need to scan more for metrics.
                break

        if out_rank == 0:
            # Algorithm-1 style no_match: no process row survives code + threshold filters.
            kept_rows.append({
                "query_id": qid,
                "component_name": query,
                "rank": 1,
                "raw_retrieval_rank": None,
                "query_pred_product": query_pred_product,
                "candidate_id": "NO_MATCH",
                "candidate_product": "",
                "candidate_activity": "no_match",
                "candidate_text": "no_match",
                "score": 0.0,
                "method": "flamingo_algorithm1_v3_no_match",
            })

    return pd.DataFrame(product_rows), pd.DataFrame(kept_rows), pd.DataFrame(audit_rows)
