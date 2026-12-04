# -*- coding: utf-8 -*-
"""
阶段1 脚本:统计检验与可视化

核心:利用"相同文本"的配对设计做 Wilcoxon 符号秩检验,
而不是把180条数据当独立样本粗暴地做两组均值比较。

用法:
    pip install scipy matplotlib pandas
    python 03_diagnose_stats.py --input results/Lq_per_utterance.csv --out_dir results/
"""
import argparse
import os
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon
import matplotlib.pyplot as plt


def cohens_d(x, y):
    nx, ny = len(x), len(y)
    pooled_std = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2))
    return (np.mean(x) - np.mean(y)) / pooled_std


def analyze_one_tokenizer(df, tokenizer_name, out_dir):
    sub = df[df["tokenizer"] == tokenizer_name].copy()
    print(f"\n===== Tokenizer: {tokenizer_name} =====")

    # --- 1. 整体分布对比 (箱线图) ---
    fig, ax = plt.subplots(figsize=(6, 4))
    groups_data = [sub[sub["group"] == "native"]["Lq_mean"],
                   sub[sub["l1"] == "Mandarin"]["Lq_mean"],
                   sub[sub["l1"] == "Hindi"]["Lq_mean"]]
    ax.boxplot(groups_data, labels=["Native", "Mandarin-L2", "Hindi-L2"])
    ax.set_ylabel("Quantization Loss (Lq, MSE)")
    ax.set_title(f"Lq distribution by group — {tokenizer_name}")
    fig.tight_layout()
    fig_path = os.path.join(out_dir, f"boxplot_{tokenizer_name}.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"[图] 已保存 {fig_path}")

    # --- 2. 配对检验: 按sentence_id聚合, native组均值 vs nonnative组均值 ---
    pivot = sub.groupby(["sentence_id", "group"])["Lq_mean"].mean().unstack()
    pivot = pivot.dropna()  # 保证每句话两组都有数据才纳入配对
    stat, p = wilcoxon(pivot["native"], pivot["nonnative"])
    d = cohens_d(pivot["nonnative"].values, pivot["native"].values)
    print(f"[配对检验] N句子对={len(pivot)}")
    print(f"[配对检验] native中位数Lq={pivot['native'].median():.6f}, "
          f"nonnative中位数Lq={pivot['nonnative'].median():.6f}")
    rel_increase = (pivot["nonnative"].mean() - pivot["native"].mean()) / pivot["native"].mean() * 100
    print(f"[配对检验] 相对增幅={rel_increase:.1f}%, Wilcoxon p={p:.5f}, Cohen's d={d:.3f}")

    # --- 3. 按L1背景细分 (中文 vs 印地语 谁受影响更大?) ---
    l1_summary = sub.groupby("l1")["Lq_mean"].agg(["mean", "median", "std", "count"])
    print("[按母语背景分组统计]")
    print(l1_summary)

    return {
        "tokenizer": tokenizer_name,
        "n_pairs": len(pivot),
        "native_median": pivot["native"].median(),
        "nonnative_median": pivot["nonnative"].median(),
        "relative_increase_pct": rel_increase,
        "wilcoxon_p": p,
        "cohens_d": d,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    summary_rows = []
    for tk in df["tokenizer"].unique():
        summary_rows.append(analyze_one_tokenizer(df, tk, args.out_dir))

    summary_df = pd.DataFrame(summary_rows)
    out_path = os.path.join(args.out_dir, "diagnose_summary.csv")
    summary_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n[完成] 汇总结果写入 {out_path}")
    print(summary_df)


if __name__ == "__main__":
    main()
