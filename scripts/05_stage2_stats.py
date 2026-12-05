# -*- coding: utf-8 -*-
"""
阶段2 脚本 05:ΔWER 的统计检验与作图

输入: results/asr_per_item.csv (04 生成, 每条转写一行, 已有 n_err / n_ref / hyp / mel_l1)

为什么需要"截断 WER"(主指标):
  04 的结果里, 少数几条重建音频让 Whisper 陷入了无限重复(幻觉循环),
  例如 LXC_arctic_a0450 在 EnCodec k=16/32 时输出了近 400 个词, 一条就把 L2 组的 WER 拉高约 10 个百分点。
  所以主指标对每条音频的错误词数做截断:最多算到参考词数(即单条 WER 最高 100%)。
  原始(不截断)WER 一并报告, 幻觉条数单独统计 —— 结论不应依赖于一两条极端值。

报告内容(每个 tokenizer x 前 k 层):
  ΔWER         = WER(重建) − WER(原始音频), 分组:l2 / native_clean / native_matched
  accent_gap   = ΔWER(l2) − ΔWER(native_matched)   <- 噪声已对齐后, L2 多掉了多少 WER
  95% CI       对 100 个句子做 bootstrap
  speaker_perm 8 位说话人(4 L2 vs 4 母语加噪)的 ΔWER 均值差, 70 种分法的精确检验(双侧最小 p≈0.029)
横轴用码率(kbps)让两个 tokenizer 可比:
  EnCodec 24kHz:每层 75 帧/秒 x 10 bit = 0.75 kbps;  SpeechTokenizer:每层 50 帧/秒 x 10 bit = 0.5 kbps

输出:
  results/stage2_delta_wer.csv
  results/figures/delta_wer_vs_bitrate.png
  results/figures/accent_gap_vs_bitrate.png
  results/figures/equal_damage_l2_vs_native.png   等损伤比较(第 3 张图)

用法:
    python scripts/05_stage2_stats.py
"""
import argparse
import itertools
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KBPS_PER_LAYER = {"encodec": 0.75, "speechtokenizer": 0.5}
CELLS = ["l2", "native_clean", "native_matched"]
CELL_COLOR = {"l2": "#f47230", "native_matched": "#257de0", "native_clean": "#9c9c9c"}
CELL_LABEL = {"l2": "L2 (original)", "native_matched": "Native + matched noise", "native_clean": "Native (clean)"}
TOK_STYLE = {"speechtokenizer": "-", "encodec": "--"}
TOK_COLOR = {"speechtokenizer": "#257de0", "encodec": "#00b894"}
TOK_LABEL = {"speechtokenizer": "SpeechTokenizer", "encodec": "EnCodec"}
TEXT, GRID = "#333333", "#e6e6e6"
N_BOOT = 2000


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def sentence_sums(d, err_col):
    """按句子汇总:错误词数之和、参考词数之和"""
    g = d.groupby("sentence_id")[[err_col, "n_ref"]].sum()
    return g[err_col], g["n_ref"]


def delta_wer_boot(rec, orig, err_col, rng, sents):
    """rec/orig: 同一组音频的重建版本和原始版本。返回 ΔWER 点估计和对句子的 bootstrap 样本"""
    er, nr = sentence_sums(rec, err_col)
    eo, no = sentence_sums(orig, err_col)
    er, nr, eo, no = [s.reindex(sents).fillna(0).values for s in (er, nr, eo, no)]
    point = er.sum() / nr.sum() - eo.sum() / no.sum()
    idx = rng.integers(0, len(sents), size=(N_BOOT, len(sents)))
    boot = er[idx].sum(1) / nr[idx].sum(1) - eo[idx].sum(1) / no[idx].sum(1)
    return point, boot


def speaker_delta(rec, orig, err_col):
    r = rec.groupby("speaker")[[err_col, "n_ref"]].sum()
    o = orig.groupby("speaker")[[err_col, "n_ref"]].sum()
    return r[err_col] / r["n_ref"] - o[err_col] / o["n_ref"]


def perm_test(a, b):
    vals = np.concatenate([a, b])
    n = len(a)
    obs = a.mean() - b.mean()
    diffs = []
    for idx in itertools.combinations(range(len(vals)), n):
        m = np.zeros(len(vals), bool)
        m[list(idx)] = True
        diffs.append(vals[m].mean() - vals[~m].mean())
    return float((np.abs(diffs) >= abs(obs) - 1e-12).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results/asr_per_item.csv")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    fig_dir = os.path.join(args.out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    pd.set_option("display.width", 200)

    d = pd.read_csv(args.input)
    d["hyp_words"] = d["hyp"].fillna("").astype(str).str.split().str.len()
    d["n_err_clip"] = np.minimum(d["n_err"], d["n_ref"])
    d["halluc"] = d["hyp_words"] > 2 * d["n_ref"]
    sents = sorted(d["sentence_id"].unique())

    # 0. 幻觉统计
    h = d[d["halluc"]]
    print(f"[幻觉] 输出词数 > 2 x 参考词数 的转写: {len(h)} / {len(d)} 条")
    if len(h):
        print(h.groupby(["tokenizer", "k", "cell"]).size().to_string())

    # 1. 每个 tokenizer x k x cell 的 ΔWER(截断 / 原始) + CI
    rows = []
    boots = {}
    for tok in ["encodec", "speechtokenizer"]:
        for k in sorted(d.loc[d["tokenizer"] == tok, "k"].unique()):
            for cell in CELLS:
                rec = d[(d["tokenizer"] == tok) & (d["k"] == k) & (d["cell"] == cell)]
                orig = d[(d["tokenizer"] == "orig") & (d["cell"] == cell)]
                p, b = delta_wer_boot(rec, orig, "n_err_clip", rng, sents)
                p_raw, _ = delta_wer_boot(rec, orig, "n_err", rng, sents)
                boots[(tok, k, cell)] = b
                rows.append({"tokenizer": tok, "k": k, "kbps": k * KBPS_PER_LAYER[tok], "cell": cell,
                             "delta_wer": p * 100, "ci_low": np.percentile(b, 2.5) * 100,
                             "ci_high": np.percentile(b, 97.5) * 100, "delta_wer_raw": p_raw * 100,
                             "n_halluc": int(rec["halluc"].sum()), "mel_l1": rec["mel_l1"].median()})
    res = pd.DataFrame(rows)

    # 2. 口音差距 accent_gap = ΔWER(l2) − ΔWER(native_matched), 句子 bootstrap + 说话人置换
    gaps = []
    for tok in ["encodec", "speechtokenizer"]:
        for k in sorted(res.loc[res["tokenizer"] == tok, "k"].unique()):
            gb = boots[(tok, k, "l2")] - boots[(tok, k, "native_matched")]
            pt = res.query("tokenizer==@tok and k==@k and cell=='l2'")["delta_wer"].iloc[0] - \
                res.query("tokenizer==@tok and k==@k and cell=='native_matched'")["delta_wer"].iloc[0]
            sp = {}
            for cell in ["l2", "native_matched"]:
                rec = d[(d["tokenizer"] == tok) & (d["k"] == k) & (d["cell"] == cell)]
                orig = d[(d["tokenizer"] == "orig") & (d["cell"] == cell)]
                sp[cell] = speaker_delta(rec, orig, "n_err_clip")
            gaps.append({"tokenizer": tok, "k": k, "kbps": k * KBPS_PER_LAYER[tok],
                         "accent_gap": pt, "gap_ci_low": np.percentile(gb, 2.5) * 100,
                         "gap_ci_high": np.percentile(gb, 97.5) * 100,
                         "speaker_perm_p": perm_test(sp["l2"].values, sp["native_matched"].values),
                         "l2_speakers": {s: round(v * 100, 1) for s, v in sp["l2"].items()},
                         "nm_speakers": {s: round(v * 100, 1) for s, v in sp["native_matched"].items()}})
    gap = pd.DataFrame(gaps)

    out = res.merge(gap[["tokenizer", "k", "accent_gap", "gap_ci_low", "gap_ci_high", "speaker_perm_p"]],
                    on=["tokenizer", "k"], how="left")
    out.to_csv(os.path.join(args.out_dir, "stage2_delta_wer.csv"), index=False, encoding="utf-8")

    base = d[d["tokenizer"] == "orig"].groupby("cell")[["n_err_clip", "n_ref"]].sum()
    print("\n[原始音频 WER, 截断后 %]")
    print((base["n_err_clip"] / base["n_ref"] * 100).round(2).to_string())
    for tok in ["encodec", "speechtokenizer"]:
        s = res[res["tokenizer"] == tok]
        print(f"\n===== {tok}: ΔWER(百分点, 截断后) =====")
        print(s.pivot(index="k", columns="cell", values="delta_wer").round(2).to_string())
        print(f"----- {tok}: ΔWER(不截断, 对照) -----")
        print(s.pivot(index="k", columns="cell", values="delta_wer_raw").round(2).to_string())
    print("\n===== 口音差距 accent_gap = ΔWER(L2) − ΔWER(母语加匹配噪声), 百分点 =====")
    print(gap[["tokenizer", "k", "kbps", "accent_gap", "gap_ci_low", "gap_ci_high", "speaker_perm_p"]]
          .round(3).to_string(index=False))
    print("\n[说话人 ΔWER, 百分点]")
    for g in gaps:
        print(f"  {g['tokenizer']:15s} k={g['k']:2d}  L2 {g['l2_speakers']}  |  NM {g['nm_speakers']}")

    # 3. 图1:ΔWER vs 码率
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for tok in ["speechtokenizer", "encodec"]:
        for cell in ["l2", "native_matched"]:
            s = res[(res["tokenizer"] == tok) & (res["cell"] == cell)].sort_values("kbps")
            ax.fill_between(s["kbps"], s["ci_low"], s["ci_high"], color=CELL_COLOR[cell], alpha=0.12, lw=0)
            ax.plot(s["kbps"], s["delta_wer"], TOK_STYLE[tok], color=CELL_COLOR[cell], lw=2, marker="o", ms=4,
                    label=f"{TOK_LABEL[tok]} · {CELL_LABEL[cell]}")
    ax.set_xscale("log", base=2)
    ticks = sorted(res["kbps"].unique())
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks], fontsize=8)
    ax.axhline(0, color="#999999", lw=1)
    ax.set_xlabel("Bitrate of the first k RVQ layers (kbps)", color=TEXT, fontsize=9)
    ax.set_ylabel("ΔWER (points): reconstructed − original", color=TEXT, fontsize=9)
    ax.set_title("ASR damage from keeping only the first k codebooks (Whisper-small, 95% CI)",
                 loc="left", color=TEXT, fontsize=11)
    style(ax)
    ax.legend(frameon=False, fontsize=8)
    p1 = os.path.join(fig_dir, "delta_wer_vs_bitrate.png")
    fig.savefig(p1, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4. 图2:口音差距 vs 码率
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for tok in ["speechtokenizer", "encodec"]:
        s = gap[gap["tokenizer"] == tok].sort_values("kbps")
        ax.fill_between(s["kbps"], s["gap_ci_low"], s["gap_ci_high"], color=TOK_COLOR[tok], alpha=0.15, lw=0)
        ax.plot(s["kbps"], s["accent_gap"], TOK_STYLE[tok], color=TOK_COLOR[tok], lw=2, marker="o", ms=4,
                label=TOK_LABEL[tok])
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks], fontsize=8)
    ax.axhline(0, color="#999999", lw=1)
    ax.set_xlabel("Bitrate of the first k RVQ layers (kbps)", color=TEXT, fontsize=9)
    ax.set_ylabel("Extra ΔWER for L2 speech (points)", color=TEXT, fontsize=9)
    ax.set_title("Accent gap: ΔWER(L2) − ΔWER(noise-matched native), 95% CI",
                 loc="left", color=TEXT, fontsize=11)
    style(ax)
    ax.legend(frameon=False, fontsize=9)
    p2 = os.path.join(fig_dir, "accent_gap_vs_bitrate.png")
    fig.savefig(p2, dpi=160, bbox_inches="tight")
    plt.close(fig)
    # 5. 图3:等损伤比较 —— 母语被伤害同样多时, L2 被伤害多少?
    #    横轴 = 母语加噪组的 ΔWER(这个码率下 tokenizer 对"标准发音"造成的损伤)
    #    纵轴 = L2 的 ΔWER。两个 tokenizer 的曲线如果重合, 说明 L2 多出的损伤只取决于
    #    "整体损伤有多大"(更像是 Whisper 在 L2 上更脆弱); 哪条曲线更高, 哪个 tokenizer 对 L2 更不公平。
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    for tok in ["speechtokenizer", "encodec"]:
        a = res[(res["tokenizer"] == tok) & (res["cell"] == "native_matched")].sort_values("k")
        b = res[(res["tokenizer"] == tok) & (res["cell"] == "l2")].sort_values("k")
        ax.plot(a["delta_wer"].values, b["delta_wer"].values, TOK_STYLE[tok], color=TOK_COLOR[tok],
                lw=2, marker="o", ms=5, label=TOK_LABEL[tok])
        for x, y, kb in zip(a["delta_wer"].values, b["delta_wer"].values, a["kbps"].values):
            if y > 5:  # 低码率端的点才标注, 避免右下角标签重叠
                ax.annotate(f"{kb:g} kbps", (x, y), xytext=(6, -3), textcoords="offset points",
                            fontsize=8, color=TEXT)
    lim = max(res["delta_wer"].max(), 1) * 1.05
    ax.plot([0, lim], [0, lim], color="#999999", lw=1, ls=":", label="Equal damage (y = x)")
    ax.set_xlim(-1, lim)
    ax.set_ylim(-1, lim)
    ax.set_xlabel("ΔWER on noise-matched native speech (points)", color=TEXT, fontsize=9)
    ax.set_ylabel("ΔWER on L2 speech (points)", color=TEXT, fontsize=9)
    ax.set_title("At equal damage to native speech, how much is L2 hurt?", loc="left", color=TEXT, fontsize=11)
    style(ax)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    p3 = os.path.join(fig_dir, "equal_damage_l2_vs_native.png")
    fig.savefig(p3, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[图] {p1}\n[图] {p2}\n[图] {p3}")


if __name__ == "__main__":
    main()