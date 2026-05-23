# Flamingo V3 Migration: Algorithm-1 Style

这个版本的目标是：**代码整体主线尽量按 Flamingo 论文 Algorithm 1 来写**，同时把数据替换成 V3，并按 `evaluation_metrics.md` 使用 Hit@K / MRR 评价。

## 1. 方法如何迁移到 V3

核心思路保持 Flamingo Algorithm 1：

```text
component_name
  ↓
预测 query 的中间层 code：reference_product
  ↓
在完整 process 候选库中做语义检索，得到 Top-N process rows
  ↓
每个 process row 自带 candidate reference_product
  ↓
比较 query_pred_reference_product 和 candidate reference_product
  ↓
不一致：过滤 / no_match
一致且 cosine score >= threshold：保留
  ↓
输出过滤后的 ranked process rows
  ↓
用 Hit@K / MRR 评价
```

迁移要点：V3 没有 HS code，因此用 `reference_product` 作为中间层类别。候选 EIF 对应一条 ecoinvent process row，即 `reference_product + activity_name` 的拼接文本。

## 2. 字段映射

| Flamingo 原论文 | V3 迁移版 |
|---|---|
| query text | `component_name` |
| EIF candidate | ecoinvent 一条 process row |
| EIF text | `reference_product [SEP] activity_name` |
| HS code | `reference_product` |
| no_match | 无候选通过 product/threshold 过滤 |
| Precision@1 | V3 中改用 Hit@K / MRR |

---

## 3. 文件结构

```text
.
├── run_flamingo_v3.py
├── run.py
├── requirements.txt
├── evaluation_metrics.md
├── data/
│   ├── V3/*.json
│   └── ecoinvent_process_rows.json
├── src/
│   ├── config.py
│   ├── embedding_utils.py
│   ├── v3_data.py
│   ├── flamingo_v3_algorithm1.py
│   └── evaluate_v3.py
└── outputs/
```

---

## 4. 运行指引

建议先使用项目虚拟环境，避免依赖装在不同 Python 里。

Windows (cmd)：

```bash
d:\LCA\flamingo_v3\.venv\Scripts\activate
```

或直接用虚拟环境的 Python 路径：

```bash
d:\LCA\flamingo_v3\.venv\Scripts\python.exe run_flamingo_v3.py --help
```

### 4.1 不下载大模型的 smoke test

```bash
d:\LCA\flamingo_v3\.venv\Scripts\python.exe run_flamingo_v3.py --embedder tfidf --candidate-source v3
```

这个只用于检查代码能否跑通。

### 4.2 使用 ecoinvent 候选库做 smoke test

```bash
d:\LCA\flamingo_v3\.venv\Scripts\python.exe run_flamingo_v3.py --embedder tfidf --candidate-source ecoinvent
```

### 4.3 更接近 Flamingo 的 SBERT 版本

```bash
d:\LCA\flamingo_v3\.venv\Scripts\python.exe run_flamingo_v3.py --embedder sbert --model-name sentence-transformers/all-mpnet-base-v2 --candidate-source ecoinvent
```

### 4.4 BGE embedding 版本

```bash
d:\LCA\flamingo_v3\.venv\Scripts\python.exe run_flamingo_v3.py --embedder sbert --model-name BAAI/bge-large-en-v1.5 --candidate-source ecoinvent
```

注意：BGE 只是 embedding 模型替换，不改变 Flamingo 主算法。

---

## 5. 输出文件

运行后会在 `outputs/` 下生成：

```text
v3_dataset_split.csv
candidates_*.csv
reference_products_*.csv
predictions_direct_*.csv
predictions_query_reference_product_*.csv
predictions_flamingo_algorithm1_v3_*.csv
audit_flamingo_algorithm1_v3_*.csv
metrics_direct_*.json
metrics_query_reference_product_*.json
metrics_flamingo_algorithm1_v3_*.json
per_case_*.csv
```

重点看：

| 文件 | 含义 |
|---|---|
| `predictions_flamingo_algorithm1_v3_*.csv` | Flamingo 迁移版最终排序结果 |
| `audit_flamingo_algorithm1_v3_*.csv` | 候选被保留或过滤的原因 |
| `metrics_flamingo_algorithm1_v3_*.json` | Hit@K / MRR 总体指标 |
| `per_case_flamingo_algorithm1_v3_*.csv` | 每条样本的 rank 和命中情况 |

---

## 6. 评价指标

使用 `evaluation_metrics.md` 的口径：

- `strict_hit@K`：candidate product 等于 GT product，且 candidate activity 等于 GT activity。
- `acceptable_hit@K`：candidate product 等于 GT product，且 candidate activity 属于 acceptable set。
- `preferred_mrr`：preferred activity 第一次出现位置的倒数平均值。
- `recall@K`：query 中间层预测时，GT reference_product 是否在 Top-K products 中。

---

