# CoreMap 评价指标说明文档

## 1. 核心评价指标

### 1.1 MRR（Mean Reciprocal Rank）

**定义**：
$$\text{MRR} = \frac{1}{n} \sum_{i=1}^{n} \frac{1}{rank_i}$$

其中 $rank_i$ 是第 $i$ 个样本中相关结果的排名位置（从1开始），$n$ 是总样本数。

**特点**：
- 关注**第一个相关结果的位置**
- 排名越靠前，贡献度越高（倒数关系）
- 如果没有相关结果，该样本的贡献度为 0
- 范围：[0, 1]，值越大越好

**示例**：
- 相关结果在第1位：贡献度 = 1/1 = 1.0
- 相关结果在第5位：贡献度 = 1/5 = 0.2
- 相关结果在第10位：贡献度 = 1/10 = 0.1
- 无相关结果：贡献度 = 0

### 1.2 Hit@K（Hits at K）

**定义**：
$$\text{Hit@K} = \frac{\text{Top-K中的相关结果数}}{总样本数}$$

也可表达为：
$$\text{Hit@K} = \frac{1}{n} \sum_{i=1}^{n} \mathbb{1}[rank_i \leq K]$$

其中 $\mathbb{1}[·]$ 是指示函数（相关结果在Top-K中为1，否则为0）。

**特点**：
- **二元指标**：只关心Top-K中是否有相关结果，不关心具体排名
- 常用的K值：1, 5, 10, 20
- 范围：[0, 1]，值越大越好
- Hit@1 最严格（相关结果必须第一位），Hit@20 最宽松

**示例**（Hit@5）：
- 100个样本，77个样本的相关结果在Top-5中
- Hit@5 = 77/100 = 0.77

## 2. Stage1 评价方式

### 2.1 评价目标
Stage1 是**初始检索阶段**，用于从海量候选中快速召回相关内容。

### 2.2 使用指标：Recall@K

$$\text{Recall@K} = \frac{\text{Top-K中的相关结果数}}{\text{总相关结果数}}$$

**为什么用Recall而不是Hit？**
- Stage1 需要**召回尽可能多的相关结果**
- Recall 直接衡量"相关结果覆盖率"，而不仅仅是是否存在
- 通常 Recall@10 或 Recall@20 用于 Stage1

### 2.3 评价方法

常见的 Stage1 方法：
- `bi_encoder`：双编码器（相似度计算）
- `bm25_only`：关键词匹配
- `faiss_only`：FAISS 向量检索
- `splade_only`：稀疏词表示

**Recall 曲线**：
```
Recall@1, Recall@2, ..., Recall@20
```
显示了不同 Top-K 下的召回率变化趋势。

## 3. Stage2 评价方式

### 3.1 两种评价模式

#### 3.1.1 Oracle 模式（上界评价）

**定义**：假设 Stage1 已经完美召回了所有相关结果，Stage2 的任务是从这些候选中进行**精确排序**。

**作用**：
- 衡量 Stage2 reranker 的**排序能力上界**
- 不受 Stage1 召回不足的影响
- 如果 Oracle 性能差，说明 Stage2 reranker 本身有问题

**指标**：Hit@K（严格度）、MRR（相关结果排序质量）

#### 3.1.2 Pipeline 模式（实际性能）

**定义**：Stage1 检索出 Top-K 候选 → Stage2 对这些候选进行重排。

**作用**：
- 衡量整个**两阶段系统的实际性能**
- 受 Stage1 召回不足的影响
- 更能反映真实效果

### 3.2 使用指标

对于 Stage2，使用两类指标对应不同的评价标准：

#### 3.2.1 Strict（严格模式）

$$\text{Strict Hit@K} = \frac{\text{排在前K位的"黄金标注"数量}}{总样本数}$$

**定义"黄金标注"**：
- 即 annotation level 最高的相关结果（如"最佳匹配"）
- 只有最相关的结果才计为命中

**示例**：
- 如果一个样本有3个相关结果，但只有1个是"黄金标注"
- Strict Hit@5 = 1（找到黄金标注就算命中）

#### 3.2.2 Acceptable（可接受模式）

$$\text{Acceptable Hit@K} = \frac{\text{排在前K位的任意相关结果数量}}{总样本数}$$

**定义**：
- 只要有**任意相关性等级的相关结果**在前K位，就算命中
- 标准更宽松

**示例**：
- 同一样本，如果Top-5中有任何级别的相关结果都计为命中
- Acceptable Hit@5 会高于 Strict Hit@5

#### 3.2.3 Preferred MRR

$$\text{Preferred MRR} = \frac{1}{n} \sum_{i=1}^{n} \frac{1}{rank_i^{preferred}}$$

其中 $rank_i^{preferred}$ 是排名中**最高优先级相关结果**的位置。

**特点**：
- 综合了多个相关结果的排名信息
- 对排名前列的结果更敏感（通过倒数）
- 通常作为 Stage2 的**主要优化目标**

## 4. 指标关系与应用

### 4.1 指标层级

```
Stage1: Recall@K（覆盖率）
   ↓
Stage2-Oracle: Strict Hit@K, Acceptable Hit@K, Preferred MRR（排序上界）
   ↓
Stage2-Pipeline: Strict Hit@K, Acceptable Hit@K, Preferred MRR（实际性能）
```

### 4.2 典型数值范围

| 指标 | 典型范围 | 说明 |
|------|--------|------|
| Stage1 Recall@20 | 0.80~0.95 | 初始召回能力 |
| Stage2 Strict Hit@1 | 0.60~0.80 | Pipeline 第一位准确率 |
| Stage2 Acceptable Hit@5 | 0.85~0.95 | Pipeline Top-5 覆盖率 |
| Stage2 Preferred MRR | 0.78~0.97 | 综合排名质量 |
| Oracle Preferred MRR | 0.95~0.98 | 理论上界 |

### 4.3 性能差异分析

**Pipeline vs Oracle 的 MRR 差异**：
- 差异大 → Stage1 召回不足或 Stage2 排序差
- 差异小 → 系统性能接近理论上界

**Strict vs Acceptable 的 Hit@K 差异**：
- 差异大 → 黄金标注排名相对靠后
- 差异小 → 大多数高相关结果排列靠前

## 5. 当前实验中的应用

### 5.1 Biencoder + Stage1 方案

| 阶段 | 方法 | 主要指标 | 实际数值 |
|------|------|--------|--------|
| Stage1 | bi_encoder | Recall@20 | 0.7887 |
| Stage2-Pipeline | activity_biencoder | Strict Hit@1 | 0.6901 |
| Stage2-Pipeline | activity_biencoder | Preferred MRR | 0.8158 |
| Stage2-Oracle | activity_biencoder | Preferred MRR | 0.9736 |

**分析**：
- Stage1 召回率不错，但仍有 ~21% 的相关结果未被检索
- Pipeline 与 Oracle 的 MRR 差（0.9736 - 0.8158 = 0.1578）主要来自 Stage1 召回不足

### 5.2 Cross Encoder 新尝试

| 阶段 | 方法 | 主要指标 | 实际数值 |
|------|------|--------|--------|
| Stage1 | bi_encoder | Recall@20 | 0.7606 |
| Stage2-Pipeline | activity_cross_encoder | Strict Hit@1 | 0.6831 |
| Stage2-Pipeline | activity_cross_encoder | Preferred MRR | 0.8096 |
| Stage2-Oracle | activity_cross_encoder | Preferred MRR | 0.9665 |

**分析**：
- 整体性能略低于 Biencoder 方案
- Stage1 Recall 降低，可能是不同的数据集或评估设置

## 6. 快速参考

### 指标优先级
1. **Stage1**：优先看 Recall@20（覆盖率）
2. **Stage2-Oracle**：看 Preferred MRR（理论上界）
3. **Stage2-Pipeline**：看 Preferred MRR（实际效果）、Strict Hit@1（第一位准确度）

### 常见问题排查
- **Pipeline MRR 远低于 Oracle**？→ 检查 Stage1 召回能力
- **Strict Hit 很低**？→ 检查 Stage2 排序能力或相关性标注
- **Acceptable Hit 很高但 Strict Hit 很低**？→ 黄金标注排名不够靠前

### 目标设定参考
- Stage1 Recall@20 ≥ 0.90
- Stage2 Strict Hit@1 ≥ 0.70
- Stage2 Preferred MRR ≥ 0.82
