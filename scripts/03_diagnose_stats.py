# -*- coding: utf-8 -*-
"""
阶段1 脚本 03:统计检验 + 作图(重写版, 2026-12-05)

输入: results/lq_per_utterance.csv (02 生成, 2800 条音频 x 2 个 tokenizer)

为什么重写:旧版只比较 native vs nonnative, 且把配对数据当独立样本算 Cohen's d。
现在有了噪声匹配对照组, 要回答的是四个不同的问题(对比 contrast):
    accent_matched  L2 原始        vs 母语+匹配噪声   <- 口音效应(噪声已对齐), 核心结论
    raw_gap         L2 原始        vs 母语原始        <- 不控制噪声时"看上去"的差距
    noise_effect    母语+匹配噪声  vs 母语原始        <- 单纯噪声造成的差距
    native_spread   母语主组(BDL,SLT) vs 母语对照组(RMS,CLB) <- 母语人之间本来就有的差异(参照尺)

每个对比都按句子配对(100 对):
    先对 log(Lq) 在组内说话人上取平均, 再逐句相减
    -> 比值 ratio = exp(平均差), 报告为"高出 x%"
    -> Wilcoxon 符号秩检验 p 值; 配对效应量 d_z = 平均差 / 差值标准差
    -> 对句子做 bootstrap 得到比值的 95% 置信区间
用 log 是因为 Lq 是比例型指标, 关心的是"高出百分之几"而不是绝对差。

说话人才是"口音"的真正样本单位(每组只有 4 人), 所以对核心对比再做两种检验:
    speaker_perm    8 位说话人(4 L2 + 4 母语加噪)标签全排列, C(8,4)=70 种分法, 精确双侧 p 值(最小只能到 2/70≈0.029)
    mixed_model     log(Lq) ~ is_L2 + (1|speaker) + (1|sentence), statsmodels MixedLM(装了才跑)

输出:
    results/stats_contrasts.csv     每个 tokenizer x 指标 x 对比 一行
    results/stats_by_layer.csv      每个 tokenizer x 前 k 层 x 对比 的比值和置信区间
    results/figures/layer_ratio.png 按层的比值曲线(阶段二"定位"的第一张图)
    results/figures/snr_dose_response.png  Lq 随 SNR 变化, 叠加 L2 的点

用法:
    pip install statsmodels
    python scripts/03_diagnose_stats.py
"""
import argparse
import itertools
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

TEXT, GRID = "#333333", "#e6e6e6"
CONTRAST_COLOR = {"accent_matched": "#257de0", "noise_effect": "#f47230", "native_spread": "#00b894"}
L1_COLOR = {"English": "#257de0", "Hindi": "#f47230", "Mandarin": "#00b894"}
CONTRAST_LABEL = {
    "accent_matched": "Accent (L2 vs noise-matched native)",
    "noise_effect": "Noise (matched-noise vs clean native)",
    "native_spread": "Native speaker spread (BDL,SLT vs RMS,CLB)",
    "raw_gap": "Raw gap (L2 vs clean native)",
}
N_BOOT = 2000


# ---------------------------------------------------------------- 选出每个对比的两组
def cell_mask(df, name):
    orig = df["condition"] == "original"
    if name == "l2":
        return orig & (df["group"] == "nonnative")
    if name == "native_clean":
        return orig & (df["group"] == "native")
    if name == "native_matched":
        return (df["condition"] == "matched") & (df["group"] == "native")
    if name == "native_main":
        return orig & (df["group"] == "native") & (df["subset"] == "main")
    if name == "native_control":
        return orig & (df["group"] == "native") & (df["subset"] == "control")
    if name.startswith("l1:"):
        return orig & (df["l1"] == name[3:])
    raise ValueError(name)


CONTRASTS = {
    "accent_matched": ("l2", "native_matched"),
    "raw_gap": ("l2", "native_clean"),
    "noise_effect": ("native_matched", "native_clean"),
    "native_spread": ("native_main", "native_control"),
    "mandarin_vs_matched": ("l1:Mandarin", "native_matched"),
    "hindi_vs_matched": ("l1:Hindi", "native_matched"),
}


def sentence_log_means(df, cell, metric):
    sub = df[cell_mask(df, cell)]
    return np.log(sub[metric]).groupby(sub["sentence_id"]).mean()


def paired_contrast(df, a, b, metric, rng):
    la, lb = sentence_log_means(df, a, metric), sentence_log_means(df, b, metric)
    idx = la.index.intersection(lb.index)
    d = (la[idx] - lb[idx]).values
    boot = np.array([rng.choice(d, len(d)).mean() for _ in range(N_BOOT)])
    try:
        p = wilcoxon(d).pvalue
    except ValueError:
        p = np.nan
    return {
        "n_pairs": len(d),
        "ratio": float(np.exp(d.mean())),
        "pct_higher": float((np.exp(d.mean()) - 1) * 100),
        "ci_low_pct": float((np.exp(np.percentile(boot, 2.5)) - 1) * 100),
        "ci_high_pct": float((np.exp(np.percentile(boot, 97.5)) - 1) * 100),
        "wilcoxon_p": float(p),
        "d_z": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.nan,
        "frac_sentences_higher": float((d > 0).mean()),
    }


# ---------------------------------------------------------------- 说话人层面的检验
def speaker_permutation(df, metric):
    """L2 原始(4 人) vs 母语加匹配噪声(4 人), 说话人均值的差, 70 种标签分配的精确检验"""
    a, b = df[cell_mask(df, "l2")], df[cell_mask(df, "native_matched")]
    l2 = np.log(a[metric]).groupby(a["speaker"]).mean()
    nat = np.log(b[metric]).groupby(b["speaker"]).mean()
    vals = np.concatenate([l2.values, nat.values])
    n = len(l2)
    obs = vals[:n].mean() - vals[n:].mean()
    perms = []
    for idx in itertools.combinations(range(len(vals)), n):
        mask = np.zeros(len(vals), bool)
        mask[list(idx)] = True
        perms.append(vals[mask].mean() - vals[~mask].mean())
    perms = np.array(perms)
    p = float((np.abs(perms) >= abs(obs) - 1e-12).mean())
    return {"speaker_ratio": float(np.exp(obs)), "speaker_perm_p": p, "n_perms": len(perms),
            "speaker_means": {**{f"L2:{k}": round(float(np.exp(v)), 5) for k, v in l2.items()},
                              **{f"NM:{k}": round(float(np.exp(v)), 5) for k, v in nat.items()}}}


def mixed_model(df, metric):
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        return {"mm_ratio": np.nan, "mm_p": np.nan, "mm_note": "statsmodels 未安装"}
    sub = df[cell_mask(df, "l2") | cell_mask(df, "native_matched")].copy()
    sub["y"] = np.log(sub[metric])
    sub["is_l2"] = (sub["group"] == "nonnative").astype(int)
    try:
        md = smf.mixedlm("y ~ is_l2", sub, groups="speaker",
                         vc_formula={"sentence": "0 + C(sentence_id)"})
        fit = md.fit(reml=True)
        return {"mm_ratio": float(np.exp(fit.params["is_l2"])), "mm_p": float(fit.pvalues["is_l2"]), "mm_note": ""}
    except Exception as ex:
        return {"mm_ratio": np.nan, "mm_p": np.nan, "mm_note": f"拟合失败: {ex}"}


# ---------------------------------------------------------------- 作图
def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_layer_ratio(layer_df, out_path):
    toks = list(layer_df["tokenizer"].unique())
    fig, axes = plt.subplots(1, len(toks), figsize=(5.2 * len(toks), 3.8))
    axes = np.atleast_1d(axes)
    for ax, tok in zip(axes, toks):
        sub = layer_df[layer_df["tokenizer"] == tok]
        for cname, color in CONTRAST_COLOR.items():
            s = sub[sub["contrast"] == cname].sort_values("k")
            ax.fill_between(s["k"], s["ci_low_pct"], s["ci_high_pct"], color=color, alpha=0.15, lw=0)
            ax.plot(s["k"], s["pct_higher"], color=color, lw=2, marker="o", ms=4, label=CONTRAST_LABEL[cname])
        ax.axhline(0, color="#999999", lw=1)
        if sub["k"].max() > 8:
            ax.set_xscale("log", base=2)
        ks = sorted(sub["k"].unique())
        ticks = [k for k in ks if k in (1, 2, 4, 8, 16, 32)]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_xlabel("Number of RVQ layers used (k)", color=TEXT, fontsize=9)
        ax.set_ylabel("Lq difference (%)", color=TEXT, fontsize=9)
        ax.set_title(tok, loc="left", color=TEXT, fontsize=11)
        style(ax)
    axes[-1].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("How much higher is the relative quantization loss? (sentence-paired, 95% bootstrap CI)",
                 x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[图] {out_path}")


def plot_dose_response(df, out_path, metric="rel_full"):
    toks = list(df["tokenizer"].unique())
    fig, axes = plt.subplots(1, len(toks), figsize=(5.2 * len(toks), 3.8))
    axes = np.atleast_1d(axes)
    for ax, tok in zip(axes, toks):
        sub = df[df["tokenizer"] == tok]
        nat = sub[sub["group"] == "native"]
        ax.scatter(nat["achieved_snr_db"], nat[metric], s=5, color="#9dc8f7", alpha=0.35, linewidths=0)
        bins = np.arange(15, 70, 5)
        b = pd.cut(nat["achieved_snr_db"], bins)
        med = nat.groupby(b, observed=True)[metric].median()
        centers = [iv.mid for iv in med.index]
        ax.plot(centers, med.values, color=L1_COLOR["English"], lw=2, marker="o", ms=4,
                label="Native, clean + added noise (median)")
        l2 = sub[(sub["group"] == "nonnative") & (sub["achieved_snr_db"] < 80)]
        for l1 in ["Hindi", "Mandarin"]:
            s = l2[l2["l1"] == l1]
            ax.scatter(s["achieved_snr_db"], s[metric], s=9, color=L1_COLOR[l1], alpha=0.6,
                       linewidths=0, label=f"L2 ({l1}), original")
        ax.set_yscale("log")
        ax.set_xlabel("Rough SNR (dB)", color=TEXT, fontsize=9)
        ax.set_ylabel(f"Lq ({metric}, log scale)", color=TEXT, fontsize=9)
        ax.set_title(tok, loc="left", color=TEXT, fontsize=11)
        style(ax)
    axes[-1].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Does noise alone explain the L2 points? (L2 above the native curve = extra loss beyond noise)",
                 x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[图] {out_path}")


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results/lq_per_utterance.csv")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    fig_dir = os.path.join(args.out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    pd.set_option("display.width", 200)

    df = pd.read_csv(args.input)
    layer_cols = sorted([c for c in df.columns if re.fullmatch(r"rel_k\d+", c)], key=lambda c: int(c[5:]))

    # 1. 主指标:rel_full 和 rel_k1, 全部对比
    rows = []
    for tok in df["tokenizer"].unique():
        sub = df[df["tokenizer"] == tok]
        for metric in ["rel_full", "rel_k1", "mse_full"]:
            for cname, (a, b) in CONTRASTS.items():
                rows.append({"tokenizer": tok, "metric": metric, "contrast": cname, "A": a, "B": b,
                             **paired_contrast(sub, a, b, metric, rng)})
    res = pd.DataFrame(rows)

    # 2. 核心对比的说话人层面检验
    extra = []
    for tok in df["tokenizer"].unique():
        sub = df[df["tokenizer"] == tok]
        for metric in ["rel_full", "rel_k1"]:
            sp = speaker_permutation(sub, metric)
            mm = mixed_model(sub, metric)
            extra.append({"tokenizer": tok, "metric": metric, "contrast": "accent_matched",
                          **{k: v for k, v in sp.items() if k != "speaker_means"}, **mm})
            print(f"[说话人均值] {tok} {metric}: {sp['speaker_means']}")
    res = res.merge(pd.DataFrame(extra), on=["tokenizer", "metric", "contrast"], how="left")
    out_csv = os.path.join(args.out_dir, "stats_contrasts.csv")
    res.to_csv(out_csv, index=False, encoding="utf-8")

    show = ["tokenizer", "metric", "contrast", "pct_higher", "ci_low_pct", "ci_high_pct",
            "wilcoxon_p", "d_z", "frac_sentences_higher", "speaker_perm_p", "mm_ratio", "mm_p"]
    print("\n[对比结果]  pct_higher = A 比 B 的 Lq 高出的百分比(按句子配对), 括号外是点估计")
    for metric in ["rel_full", "rel_k1"]:
        print(f"\n--- 指标 {metric} ---")
        print(res[res["metric"] == metric][show].round(4).to_string(index=False))
    notes = res["mm_note"].dropna().unique() if "mm_note" in res else []
    for n in notes:
        if n:
            print(f"[混合模型] {n}")

    # 3. 按层:每个 k 的三条主对比
    lrows = []
    for tok in df["tokenizer"].unique():
        sub = df[df["tokenizer"] == tok]
        for c in layer_cols:
            if sub[c].isna().all():
                continue
            for cname in ["accent_matched", "noise_effect", "native_spread", "raw_gap"]:
                a, b = CONTRASTS[cname]
                lrows.append({"tokenizer": tok, "k": int(c[5:]), "contrast": cname,
                              **paired_contrast(sub, a, b, c, rng)})
    layer_df = pd.DataFrame(lrows)
    layer_df.to_csv(os.path.join(args.out_dir, "stats_by_layer.csv"), index=False, encoding="utf-8")
    print("\n[按层] 口音效应(噪声已匹配) pct_higher, 选几个 k:")
    pick = layer_df[(layer_df["contrast"] == "accent_matched") & (layer_df["k"].isin([1, 2, 4, 8, 16, 32]))]
    print(pick.pivot(index="k", columns="tokenizer", values="pct_higher").round(1).to_string())

    # 4. 图
    plot_layer_ratio(layer_df, os.path.join(fig_dir, "layer_ratio.png"))
    plot_dose_response(df, os.path.join(fig_dir, "snr_dose_response.png"))
    print(f"\n[完成] {out_csv}")


if __name__ == "__main__":
    main()