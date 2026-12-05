# -*- coding: utf-8 -*-
"""
阶段0 脚本 01b:按说话人检查"底噪"(录音背景噪声)水平

为什么要做:01 的结果里 BWC/LXC 几乎没有被切掉静音(trimmed_pct≈0),
而母语组切掉了 2~10%。一个可能的原因是这两位的录音底噪偏高,
导致"比峰值低 30 dB"这条线下根本没有静音段。
如果底噪确实更高, codec 会把比特花在噪声上, Lq 也可能因此变大 ——
这就和"口音"混在一起了, 必须在跑 02 之前弄清楚。

做法(在原始 16 kHz 音频上, 不受 01 的处理影响):
    逐帧算能量(25 ms 窗, 10 ms 步长), 转成 dB
    noise_db  = 帧能量的第 5 百分位   (≈ 最安静的那些帧, 即底噪)
    speech_db = 帧能量的第 95 百分位  (≈ 说话最响的部分)
    snr_db    = speech_db - noise_db  (粗略的信噪比)
    edge_db   = 开头 + 结尾各 150 ms 的能量相对峰值的 dB (看首尾到底是不是安静的)

用法:
    python scripts/01b_check_noise_floor.py
"""
import argparse

import librosa
import numpy as np
import pandas as pd


def frame_db(wav, sr):
    rms = librosa.feature.rms(y=wav, frame_length=int(0.025 * sr), hop_length=int(0.010 * sr))[0]
    return 20 * np.log10(rms + 1e-10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="metadata/metadata_processed.csv")
    ap.add_argument("--out_csv", default="metadata/noise_floor.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.metadata)
    rows = []
    for _, r in df.iterrows():
        wav, sr = librosa.load(r["raw_audio_path"], sr=None, mono=True)
        db = frame_db(wav, sr)
        peak_db = db.max()
        n_edge = int(0.150 * sr)
        edge = np.concatenate([wav[:n_edge], wav[-n_edge:]])
        edge_db = 20 * np.log10(np.sqrt(np.mean(edge ** 2)) + 1e-10)
        rows.append({
            "utt_id": r["utt_id"],
            "noise_db": np.percentile(db, 5),
            "speech_db": np.percentile(db, 95),
            "snr_db": np.percentile(db, 95) - np.percentile(db, 5),
            "edge_rel_peak_db": edge_db - peak_db,
        })

    out = df[["utt_id", "speaker", "group", "subset", "l1"]].merge(pd.DataFrame(rows), on="utt_id")
    out.to_csv(args.out_csv, index=False, encoding="utf-8")

    summary = out.groupby(["group", "subset", "speaker"])[
        ["noise_db", "speech_db", "snr_db", "edge_rel_peak_db"]
    ].median()
    print("[按说话人的中位数]  noise_db=底噪  snr_db=粗略信噪比  edge_rel_peak_db=首尾150ms相对峰值")
    print(summary.round(1).to_string())
    print(f"\n[完成] 逐条结果写入 {args.out_csv}")


if __name__ == "__main__":
    main()
    