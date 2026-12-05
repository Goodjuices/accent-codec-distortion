# -*- coding: utf-8 -*-
"""
阶段0 脚本 01:统一预处理(所有说话人走完全相同的流程)

相对旧版的改动(2026-12-05):
    1. 顺序改为 先切首尾静音 -> 再做响度归一化
       (旧版先归一化再切, 静音段会参与响度测量, 不同说话人的静音长度不同会带来偏差)
    2. 只处理一次 16 kHz 版本, 24 kHz 版本由处理好的 16 kHz 音频直接升采样得到
       -> 两个版本内容完全一致, 且所有说话人都只含 8 kHz 以下的频率(带宽一致)
    3. 记录每条音频的原始响度、切静音前后时长、是否触发了防削波,
       并按说话人汇总打印 —— 这些数字本身就能说明两个语料库的录音条件差多少
    4. (2026-12-05 第二次修改) 所有音频先低通到 7 kHz:
       语谱图显示 CMU ARCTIC 的内容在约 7.5 kHz 就截止了, 而镜像里的 L2-ARCTIC 一直到 8 kHz,
       统一低通把这最后一点带宽差异也抹平
    5. 默认输入改为 01d 生成的 metadata_all.csv (原始 + 加噪对照), 汇总表按 condition 分组

输入: metadata/metadata_all.csv (01d 生成, 音频均为 16 kHz)
输出: data/processed/16k/*.wav   给 SpeechTokenizer
      data/processed/24k/*.wav   给 EnCodec
      metadata/metadata_all_processed.csv

用法:
    python scripts/01_preprocess_audio.py
"""
import argparse
import os

import librosa
import numpy as np
import pandas as pd
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

SR_IN = 16000
SR_ENCODEC = 24000


def process_one(in_path, target_lufs, top_db, lowpass_hz):
    wav, sr = librosa.load(in_path, sr=None, mono=True)
    if sr != SR_IN:
        raise ValueError(f"{in_path} 采样率是 {sr}, 预期 {SR_IN}")
    dur_raw = len(wav) / sr

    # 0. 统一低通(零相位, 不引入时移)
    if lowpass_hz and lowpass_hz > 0:
        sos = butter(8, lowpass_hz, btype="low", fs=sr, output="sos")
        wav = sosfiltfilt(sos, wav).astype(np.float32)

    # 1. 切首尾静音(top_db: 比整段最大能量低多少 dB 以下算静音)
    wav, _ = librosa.effects.trim(wav, top_db=top_db)
    dur_trim = len(wav) / sr

    # 2. 响度归一化到 target_lufs
    meter = pyln.Meter(sr)
    loud_before = meter.integrated_loudness(wav)
    if np.isfinite(loud_before):
        wav = pyln.normalize.loudness(wav, loud_before, target_lufs)

    # 3. 防削波:峰值超过 0.99 就整体缩小
    peak = float(np.abs(wav).max())
    limited = peak > 0.99
    if limited:
        wav = wav / peak * 0.99

    return wav.astype(np.float32), {
        "dur_raw_s": round(dur_raw, 3),
        "dur_trim_s": round(dur_trim, 3),
        "lufs_raw": round(float(loud_before), 2) if np.isfinite(loud_before) else np.nan,
        "peak_limited": limited,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="metadata/metadata_all.csv")
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--out_csv", default="metadata/metadata_all_processed.csv")
    ap.add_argument("--target_lufs", type=float, default=-23.0)
    ap.add_argument("--top_db", type=float, default=30.0)
    ap.add_argument("--lowpass_hz", type=float, default=7000.0, help="0 表示不做低通")
    args = ap.parse_args()

    df = pd.read_csv(args.metadata)
    d16 = os.path.join(args.out_dir, "16k")
    d24 = os.path.join(args.out_dir, "24k")
    os.makedirs(d16, exist_ok=True)
    os.makedirs(d24, exist_ok=True)

    stats, p16, p24 = [], [], []
    for i, row in df.iterrows():
        wav16, st = process_one(row["raw_audio_path"], args.target_lufs, args.top_db, args.lowpass_hz)
        wav24 = librosa.resample(wav16, orig_sr=SR_IN, target_sr=SR_ENCODEC)

        out16 = os.path.join(d16, f"{row['utt_id']}.wav").replace("\\", "/")
        out24 = os.path.join(d24, f"{row['utt_id']}.wav").replace("\\", "/")
        sf.write(out16, wav16, SR_IN)
        sf.write(out24, wav24, SR_ENCODEC)

        stats.append(st)
        p16.append(out16)
        p24.append(out24)
        if (i + 1) % 200 == 0:
            print(f"  已处理 {i + 1}/{len(df)}")

    df = pd.concat([df, pd.DataFrame(stats)], axis=1)
    df["proc_16k_path"] = p16
    df["proc_24k_path"] = p24
    df.to_csv(args.out_csv, index=False, encoding="utf-8")
    print(f"\n[完成] {len(df)} 条写入 {args.out_csv}")

    # 按说话人汇总:录音条件差异一目了然
    keys = (["condition"] if "condition" in df.columns else []) + ["group", "subset", "speaker"]
    g = df.groupby(keys)
    summary = g.agg(
        dur_raw=("dur_raw_s", "mean"),
        dur_trim=("dur_trim_s", "mean"),
        lufs_raw=("lufs_raw", "mean"),
        n_peak_limited=("peak_limited", "sum"),
    )
    summary["trimmed_pct"] = (1 - g["dur_trim_s"].sum() / g["dur_raw_s"].sum()) * 100
    print("\n[按说话人汇总] dur=平均时长(秒)  trimmed_pct=切掉的静音占比(%)  lufs_raw=原始响度")
    print(summary.round(2).to_string())
    print(f"\n[检查] 原始响度无法测量的条数: {df['lufs_raw'].isna().sum()}")


if __name__ == "__main__":
    main()