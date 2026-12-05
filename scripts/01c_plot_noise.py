# -*- coding: utf-8 -*-
"""
阶段0 脚本 01c:把"底噪差异"画出来(既是自检, 也是视频里要用的图)

图1 results/figures/spectrogram_noise_compare.png
    同一句话, 4 位说话人的原始音频语谱图, 统一用"相对本条峰值的 dB"、同一色阶。
    底噪高的录音, 在没说话的地方/频带里会是一层浅色的"雾"; 干净的录音那里是白的。
图2 results/figures/snr_by_speaker.png
    每位说话人 100 句的粗略信噪比分布(来自 01b 的 noise_floor.csv)

用法:
    python scripts/01c_plot_noise.py --sentence arctic_a0014
"""
import argparse
import os

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 颜色按母语背景固定分配(不随数据顺序变化)
L1_COLOR = {"English": "#257de0", "Hindi": "#f47230", "Mandarin": "#00b894"}
SPK_ORDER = ["CLB", "RMS", "BDL", "SLT", "ASI", "TNI", "BWC", "LXC"]
TEXT = "#333333"
GRID = "#e6e6e6"


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT, labelsize=9)


def plot_spectrograms(meta, sentence, out_path, speakers=("BDL", "SLT", "BWC", "TNI")):
    fig, axes = plt.subplots(len(speakers), 1, figsize=(8, 2.0 * len(speakers)), sharex=True)
    im = None
    for ax, spk in zip(axes, speakers):
        r = meta[(meta["speaker"] == spk) & (meta["sentence_id"] == sentence)].iloc[0]
        wav, sr = librosa.load(r["raw_audio_path"], sr=None, mono=True)
        S = np.abs(librosa.stft(wav, n_fft=512, hop_length=160))
        S_db = librosa.amplitude_to_db(S, ref=np.max)  # 相对本条峰值
        t = np.arange(S_db.shape[1]) * 160 / sr
        f = np.linspace(0, sr / 2, S_db.shape[0]) / 1000
        im = ax.pcolormesh(t, f, S_db, cmap="Blues", vmin=-80, vmax=0, shading="auto")
        ax.set_ylabel("kHz", color=TEXT, fontsize=9)
        ax.set_title(f"{spk}  ({r['l1']})", loc="left", color=TEXT, fontsize=10)
        style(ax)
    axes[-1].set_xlabel("Time (s)", color=TEXT, fontsize=9)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label("dB relative to utterance peak", color=TEXT, fontsize=9)
    cb.outline.set_visible(False)
    fig.suptitle(f"Same sentence ({sentence}), raw 16 kHz audio", x=0.02, ha="left",
                 color=TEXT, fontsize=11)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[图] {out_path}")


def plot_snr(noise, out_path):
    spk_l1 = noise.drop_duplicates("speaker").set_index("speaker")["l1"]
    order = [s for s in SPK_ORDER if s in spk_l1.index]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    rng = np.random.default_rng(0)
    for i, spk in enumerate(order):
        v = noise.loc[noise["speaker"] == spk, "snr_db"].values
        c = L1_COLOR[spk_l1[spk]]
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=9, color=c, alpha=0.45, linewidths=0)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([i - 0.28, i + 0.28], [med, med], color=TEXT, lw=2)
        ax.plot([i, i], [q1, q3], color=TEXT, lw=1)
    # 纵轴截到 0~80 dB; 超出的点(通常是含整段数字静音 = 全 0 采样的文件)在图上标注
    ymax = 80
    ax.set_ylim(0, ymax)
    for i, spk in enumerate(order):
        sub = noise[(noise["speaker"] == spk) & (noise["snr_db"] > ymax)]
        if len(sub):
            ax.annotate(f"{len(sub)} off-scale ↑", (i, ymax), xytext=(0, -12),
                        textcoords="offset points", ha="center", fontsize=8, color=TEXT)
            print(f"    [离群] {spk}: {sub['utt_id'].tolist()} (snr > {ymax} dB, 多半含全 0 的数字静音段)")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_ylabel("Rough SNR (dB)\n95th − 5th pct frame energy", color=TEXT, fontsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    style(ax)
    for l1, c in L1_COLOR.items():
        ax.scatter([], [], color=c, s=25, label=l1)
    ax.legend(frameon=False, fontsize=9, loc="upper right", title="L1", title_fontsize=9)
    ax.set_title("Recording noise differs by corpus: L2-ARCTIC speakers are noisier",
                 loc="left", color=TEXT, fontsize=11)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[图] {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="metadata/metadata_processed.csv")
    ap.add_argument("--noise_csv", default="metadata/noise_floor.csv")
    ap.add_argument("--sentence", default="arctic_a0014")
    ap.add_argument("--fig_dir", default="results/figures")
    args = ap.parse_args()

    os.makedirs(args.fig_dir, exist_ok=True)
    meta = pd.read_csv(args.metadata)
    plot_spectrograms(meta, args.sentence, os.path.join(args.fig_dir, "spectrogram_noise_compare.png"))
    plot_snr(pd.read_csv(args.noise_csv), os.path.join(args.fig_dir, "snr_by_speaker.png"))


if __name__ == "__main__":
    main()