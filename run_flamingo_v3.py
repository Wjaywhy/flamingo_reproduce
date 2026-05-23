"""Run Flamingo Algorithm-1 style migration on V3.

Fast smoke test:
  python run_flamingo_v3.py --embedder tfidf --candidate-source v3

Larger candidate-pool test:
  python run_flamingo_v3.py --embedder tfidf --candidate-source ecoinvent

Neural run closer to Flamingo:
  python run_flamingo_v3.py --embedder sbert --model-name sentence-transformers/all-mpnet-base-v2 --candidate-source ecoinvent

BGE run, if you want to align with Matching_biender's base embedding:
  python run_flamingo_v3.py --embedder sbert --model-name BAAI/bge-large-en-v1.5 --candidate-source ecoinvent
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import COSINE_THRESHOLD, ECOINVENT_CANDIDATES, MODEL_NAME, OUTPUT_DIR, RETRIEVE_POOL_SIZE, TOPK_OUTPUTS, V3_DIR
from src.evaluate_v3 import evaluate_predictions, product_recall
from src.flamingo_v3_algorithm1 import run_direct_process_retrieval, run_flamingo_algorithm1_v3
from src.v3_data import build_v3_candidate_rows, load_ecoinvent_candidates, load_v3_dataset, unique_products


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def print_metrics(title: str, metrics: dict):
    print(f"\n=== {title} ===")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v3-dir", default=str(V3_DIR))
    parser.add_argument("--candidate-source", choices=["v3", "ecoinvent"], default="ecoinvent")
    parser.add_argument("--ecoinvent-candidates", default=str(ECOINVENT_CANDIDATES))
    parser.add_argument("--embedder", choices=["sbert", "tfidf"], default="sbert")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--topk-outputs", type=int, default=TOPK_OUTPUTS)
    parser.add_argument("--retrieve-pool-size", type=int, default=RETRIEVE_POOL_SIZE)
    parser.add_argument("--cosine-threshold", type=float, default=COSINE_THRESHOLD)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading V3 dataset...")
    v3_df = load_v3_dataset(Path(args.v3_dir))
    v3_df.to_csv(out_dir / "v3_dataset_split.csv", index=False, encoding="utf-8-sig")
    print(f"V3 samples: {len(v3_df)}")

    if args.candidate_source == "v3":
        print("Building small candidate pool from V3 labels only...")
        candidates = build_v3_candidate_rows(v3_df)
    else:
        print("Loading ecoinvent process-row candidates...")
        candidates = load_ecoinvent_candidates(Path(args.ecoinvent_candidates))
    candidates.to_csv(out_dir / f"candidates_{args.candidate_source}.csv", index=False, encoding="utf-8-sig")
    products = unique_products(candidates)
    products.to_csv(out_dir / f"reference_products_{args.candidate_source}.csv", index=False, encoding="utf-8-sig")
    print(f"Process candidates: {len(candidates)}")
    print(f"Reference products: {len(products)}")

    suffix = f"{args.candidate_source}_{args.embedder}_thr{args.cosine_threshold}"

    print("Running SBERT direct-process baseline...")
    direct_preds = run_direct_process_retrieval(
        v3_df=v3_df,
        candidates=candidates,
        model_name=args.model_name,
        embedder_mode=args.embedder,
        topk_outputs=args.topk_outputs,
    )
    direct_path = out_dir / f"predictions_direct_{suffix}.csv"
    direct_preds.to_csv(direct_path, index=False, encoding="utf-8-sig")
    direct_summary, direct_per_case = evaluate_predictions(v3_df, direct_preds)
    write_json(out_dir / f"metrics_direct_{suffix}.json", direct_summary)
    direct_per_case.to_csv(out_dir / f"per_case_direct_{suffix}.csv", index=False, encoding="utf-8-sig")

    print("Running Flamingo Algorithm-1 V3 migration...")
    product_preds, flamingo_preds, audit_preds = run_flamingo_algorithm1_v3(
        v3_df=v3_df,
        candidates=candidates,
        products=products,
        model_name=args.model_name,
        embedder_mode=args.embedder,
        topk_outputs=args.topk_outputs,
        retrieve_pool_size=args.retrieve_pool_size,
        cosine_threshold=args.cosine_threshold,
    )
    product_preds.to_csv(out_dir / f"predictions_query_reference_product_{suffix}.csv", index=False, encoding="utf-8-sig")
    flamingo_preds.to_csv(out_dir / f"predictions_flamingo_algorithm1_v3_{suffix}.csv", index=False, encoding="utf-8-sig")
    audit_preds.to_csv(out_dir / f"audit_flamingo_algorithm1_v3_{suffix}.csv", index=False, encoding="utf-8-sig")

    product_summary, product_per_case = product_recall(v3_df, product_preds)
    flamingo_summary, flamingo_per_case = evaluate_predictions(v3_df, flamingo_preds)
    write_json(out_dir / f"metrics_query_reference_product_{suffix}.json", product_summary)
    write_json(out_dir / f"metrics_flamingo_algorithm1_v3_{suffix}.json", flamingo_summary)
    product_per_case.to_csv(out_dir / f"per_case_query_reference_product_{suffix}.csv", index=False, encoding="utf-8-sig")
    flamingo_per_case.to_csv(out_dir / f"per_case_flamingo_algorithm1_v3_{suffix}.csv", index=False, encoding="utf-8-sig")

    print_metrics("Direct process retrieval baseline", direct_summary)
    print_metrics("Query intermediate-code prediction: reference_product recall", product_summary)
    print_metrics("Flamingo Algorithm-1 V3 migration", flamingo_summary)

    print("\nSaved outputs to:", out_dir)


if __name__ == "__main__":
    main()
