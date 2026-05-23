import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np


def add_value_labels(ax):
    """给柱状图加数值标签"""
    for p in ax.patches:
        height = p.get_height()
        if pd.notna(height):
            ax.annotate(
                f"{height:.3f}",
                (p.get_x() + p.get_width() / 2, height),
                ha="center",
                va="bottom",
                fontsize=8,
                xytext=(0, 3),
                textcoords="offset points"
            )


def plot_metric_comparison(df, metric, save_dir):
    """
    画某一个指标的总对比图：
    横轴 = embedder | candidate_source
    柱子 = Direct vs Flamingo-like
    """
    sub = df[df["method"].isin(["Direct", "Flamingo-like"])].copy()
    sub = sub.dropna(subset=[metric])

    if sub.empty:
        print(f"Skip {metric}: no valid data.")
        return

    sub["setting"] = sub["embedder"] + " | " + sub["candidate_source"]

    pivot = sub.pivot_table(
        index="setting",
        columns="method",
        values=metric,
        aggfunc="first"
    )

    pivot = pivot.sort_index()

    ax = pivot.plot(kind="bar", figsize=(12, 6))
    ax.set_title(f"{metric}: Direct vs Flamingo-like")
    ax.set_xlabel("Experiment Setting")
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1.05)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    add_value_labels(ax)

    save_path = save_dir / f"{metric}_comparison.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {save_path}")


def plot_per_setting(df, save_dir):
    """
    每个实验设置单独画一张图：
    横轴 = 各个指标
    柱子 = Direct vs Flamingo-like
    """
    sub = df[df["method"].isin(["Direct", "Flamingo-like"])].copy()

    if sub.empty:
        print("No Direct/Flamingo-like data found.")
        return

    sub["setting"] = sub["embedder"] + " | " + sub["candidate_source"]

    metrics = [
        "strict_hit@1",
        "strict_hit@5",
        "strict_hit@20",
        "acceptable_hit@1",
        "acceptable_hit@20",
        "preferred_mrr",
    ]

    for setting in sorted(sub["setting"].unique()):
        setting_df = sub[sub["setting"] == setting]

        rows = []
        for metric in metrics:
            row = {"metric": metric}
            for method in ["Direct", "Flamingo-like"]:
                temp = setting_df[setting_df["method"] == method]
                if not temp.empty and metric in temp.columns:
                    row[method] = temp.iloc[0][metric]
                else:
                    row[method] = np.nan
            rows.append(row)

        plot_df = pd.DataFrame(rows).set_index("metric")

        ax = plot_df.plot(kind="bar", figsize=(10, 6))
        ax.set_title(f"Metric Comparison under {setting}")
        ax.set_xlabel("Metric")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()

        add_value_labels(ax)

        safe_name = setting.replace(" | ", "_").replace("/", "_")
        save_path = save_dir / f"{safe_name}_all_metrics.png"
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Saved: {save_path}")


def main():
    summary_path = Path("outputs/summary_metrics.csv")
    save_dir = Path("results")
    save_dir.mkdir(parents=True, exist_ok=True)

    if not summary_path.exists():
        raise FileNotFoundError(
            f"Cannot find {summary_path}. "
            f"Please make sure outputs/summary_metrics.csv exists first."
        )

    df = pd.read_csv(summary_path)

    print("Loaded summary file:")
    print(summary_path)
    print()

    # 生成总对比图
    metrics_to_plot = [
        "strict_hit@1",
        "strict_hit@20",
        "acceptable_hit@1",
        "preferred_mrr",
    ]

    for metric in metrics_to_plot:
        if metric in df.columns:
            plot_metric_comparison(df, metric, save_dir)
        else:
            print(f"Skip {metric}: not found in csv.")

    # 生成每个 setting 的综合图
    plot_per_setting(df, save_dir)

    print("\nAll plots have been saved to the results folder.")


if __name__ == "__main__":
    main()