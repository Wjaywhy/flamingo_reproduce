import json
from pathlib import Path
import pandas as pd


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def infer_method(filename: str) -> str:
    if "flamingo_algorithm1" in filename:
        return "Flamingo-like"
    if "direct" in filename:
        return "Direct"
    if "query_reference_product" in filename:
        return "Query Reference Product"
    return "Unknown"


def infer_embedder_and_source(folder: str, filename: str):
    text = f"{folder}_{filename}".lower()

    if "bge" in text:
        embedder = "BGE-large"
    elif "sbert" in text:
        embedder = "SBERT"
    elif "minilm" in text:
        embedder = "MiniLM"
    elif "tfidf" in text:
        embedder = "TF-IDF"
    else:
        embedder = "Unknown"

    if "ecoinvent" in text:
        source = "ecoinvent"
    elif "_v3" in text or "v3_" in text:
        source = "V3"
    else:
        source = "Unknown"

    return embedder, source


def main():
    output_root = Path("outputs")

    if not output_root.exists():
        raise FileNotFoundError("Cannot find outputs directory. Please run this script in the project root.")

    rows = []

    for metrics_file in output_root.rglob("metrics_*.json"):
        metrics = load_json(metrics_file)

        folder = metrics_file.parent.name
        filename = metrics_file.name
        method = infer_method(filename)
        embedder, source = infer_embedder_and_source(folder, filename)

        row = {
            "folder": folder,
            "file": filename,
            "embedder": embedder,
            "candidate_source": source,
            "method": method,

            # Stage2 / ranking metrics
            "strict_hit@1": metrics.get("strict_hit@1"),
            "strict_hit@5": metrics.get("strict_hit@5"),
            "strict_hit@10": metrics.get("strict_hit@10"),
            "strict_hit@20": metrics.get("strict_hit@20"),

            "acceptable_hit@1": metrics.get("acceptable_hit@1"),
            "acceptable_hit@5": metrics.get("acceptable_hit@5"),
            "acceptable_hit@10": metrics.get("acceptable_hit@10"),
            "acceptable_hit@20": metrics.get("acceptable_hit@20"),

            "preferred_mrr": metrics.get("preferred_mrr"),

            # Stage1 reference product recall metrics
            "recall@1": metrics.get("recall@1"),
            "recall@5": metrics.get("recall@5"),
            "recall@10": metrics.get("recall@10"),
            "recall@20": metrics.get("recall@20"),

            # Optional counts
            "n_samples": metrics.get("n_samples") or metrics.get("num_samples"),
        }

        rows.append(row)

    if not rows:
        print("No metrics_*.json files found under outputs/")
        return

    df = pd.DataFrame(rows)

    preferred_order = [
        "embedder",
        "candidate_source",
        "method",
        "strict_hit@1",
        "strict_hit@5",
        "strict_hit@10",
        "strict_hit@20",
        "acceptable_hit@1",
        "acceptable_hit@5",
        "acceptable_hit@10",
        "acceptable_hit@20",
        "preferred_mrr",
        "recall@1",
        "recall@5",
        "recall@10",
        "recall@20",
        "n_samples",
        "folder",
        "file",
    ]

    existing_cols = [c for c in preferred_order if c in df.columns]
    df = df[existing_cols]

    df = df.sort_values(
        by=["candidate_source", "embedder", "method", "folder", "file"],
        ascending=True
    )

    out_csv = output_root / "summary_metrics.csv"
    out_xlsx = output_root / "summary_metrics.xlsx"

    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    try:
        df.to_excel(out_xlsx, index=False)
        print(f"Saved Excel summary to: {out_xlsx}")
    except Exception as e:
        print(f"Excel export skipped: {e}")

    print(f"Saved CSV summary to: {out_csv}")
    print()
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()