# -*- coding: utf-8 -*-
"""
阶段0 脚本2/2:统一预处理

对 metadata.csv 里的每条音频做:
1. 重采样 (同时生成 24kHz 版本给 EnCodec 用, 16kHz 版本给 SpeechTokenizer 用)
2. 响度归一化 (统一到 -23 LUFS, 消除两个语料库录音音量差异)
3. 掐掉首尾静音

这一步是消除"录音条件混淆"的关键,两组数据必须用完全相同的流程处理。

用法:
    pip install librosa soundfile pyloudnorm pandas
    python 01_preprocess_audio.py --metadata metadata.csv --out_dir processed/
"""
import argparse
import os
import pandas as pd
import librosa
import soundfile as sf
import pyloudnorm as pyln
import numpy as np


def process_one(in_path, target_sr, target_lufs=-23.0):
    wav, sr = librosa.load(in_path, sr=None, mono=True)
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)

    # 响度归一化(短句子若太短，pyloudnorm的积分响度测量可能不稳定，做个保护)
    try:
        meter = pyln.Meter(target_sr)
        loudness = meter.integrated_loudness(wav)
        if np.isfinite(loudness):
            wav = pyln.normalize.loudness(wav, loudness, target_lufs)
    except Exception as e:
        print(f"    [警告] 响度归一化失败,跳过: {in_path} ({e})")

    # 去除首尾静音
    wav, _ = librosa.effects.trim(wav, top_db=30)
    # 防止削波
    peak = np.abs(wav).max()
    if peak > 0.99:
        wav = wav / peak * 0.99
    return wav.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--out_dir", default="processed")
    args = ap.parse_args()

    df = pd.read_csv(args.metadata)
    os.makedirs(os.path.join(args.out_dir, "24k"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "16k"), exist_ok=True)

    path_24k, path_16k = [], []
    n_fail = 0
    for i, row in df.iterrows():
        in_path = row["raw_audio_path"]
        if not os.path.exists(in_path):
            print(f"[跳过] 找不到文件: {in_path}")
            path_24k.append(None)
            path_16k.append(None)
            n_fail += 1
            continue

        out24 = os.path.join(args.out_dir, "24k", f"{row['utt_id']}.wav")
        out16 = os.path.join(args.out_dir, "16k", f"{row['utt_id']}.wav")

        wav24 = process_one(in_path, target_sr=24000)
        sf.write(out24, wav24, 24000)

        wav16 = process_one(in_path, target_sr=16000)
        sf.write(out16, wav16, 16000)

        path_24k.append(out24)
        path_16k.append(out16)

        if i % 20 == 0:
            print(f"  已处理 {i+1}/{len(df)}")

    df["proc_24k_path"] = path_24k
    df["proc_16k_path"] = path_16k
    out_csv = args.metadata.replace(".csv", "_processed.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[完成] 成功处理 {len(df)-n_fail}/{len(df)} 条, 失败 {n_fail} 条")
    print(f"[完成] 写入 {out_csv} (新增 proc_24k_path / proc_16k_path 两列)")


if __name__ == "__main__":
    main()
