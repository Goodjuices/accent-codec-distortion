# -*- coding: utf-8 -*-
"""
阶段3 脚本 06:准备 Adapter 的训练数据(和 100 句测试句子完全不重叠)

设计:
  两个训练集, 规模和结构对称, 只有"口音"不同:
    native    BDL(M) + SLT(F)  母语, 加上"中文组录音那种底噪"(用 01d 的方法, 噪声形状和 SNR 都取自 BWC/LXC)
    mandarin  BWC(M) + LXC(F)  中文口音, 原始录音(本来就带这种底噪)
  -> 两个 Adapter 看到的噪声条件相同, 差别只在口音。印地语(ASI, TNI)不参与训练, 留作"没见过的口音"。
  句子:从 1130 句共有句子里去掉 100 句测试句, 随机抽 600 句(540 训练 + 60 验证), 两个训练集用同一批句子。
  每个训练集 2 人 x 600 句 = 1200 条。

处理流程与测试集完全一致:
  (母语加噪) -> 01 的 process_one(7 kHz 低通 + 切静音 + -23 LUFS) -> SpeechTokenizer 编码 -> 保存码本

输出:
  data/adapter/raw/ , data/adapter/proc/      音频(已被 .gitignore 忽略)
  data/adapter/codes/<utt_id>.npy             SpeechTokenizer 码本 [8, T], int16
  metadata/adapter_data.csv

用法:
    python scripts/06_prepare_adapter_data.py
"""
import argparse
import io
import os
import random

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import HfApi, HfFileSystem

from adapter_lib import import_script, load_speechtokenizer

REPO = "changelinglab/cmul2arctic-l1cls"
META_COLS = ["corpus", "l1_label", "speaker_id", "utt_id"]
TRAIN_SETS = {"native": ["BDL", "SLT"], "mandarin": ["BWC", "LXC"]}
NOISE_SOURCE = ["BWC", "LXC"]  # 母语训练音频加的底噪取自这两位
SR = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=540)
    ap.add_argument("--n_val", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test_meta", default="metadata/metadata.csv")
    ap.add_argument("--noise_csv", default="metadata/noise_floor.csv")
    ap.add_argument("--root", default="data/adapter")
    ap.add_argument("--ckpt_dir", default="checkpoints/speechtokenizer")
    ap.add_argument("--out_csv", default="metadata/adapter_data.csv")
    args = ap.parse_args()

    m01 = import_script("01_preprocess_audio.py")
    m01d = import_script("01d_make_noisy_native.py")
    rng = np.random.default_rng(args.seed)
    for sub in ["raw", "proc", "codes"]:
        os.makedirs(os.path.join(args.root, sub), exist_ok=True)

    # --- 1. 选句子:去掉测试句 ---
    test_meta = pd.read_csv(args.test_meta)
    test_sids = set(test_meta["sentence_id"])
    api, fs = HfApi(), HfFileSystem()
    files = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet"))

    def open_pf(path):
        return pq.ParquetFile(fs.open(f"datasets/{REPO}/{path}", "rb"))

    speakers = sum(TRAIN_SETS.values(), [])
    parts = []
    for f in files:
        pf = open_pf(f)
        for rg in range(pf.num_row_groups):
            d = pf.read_row_group(rg, columns=META_COLS).to_pandas()
            d["_file"], d["_rg"], d["_row"] = f, rg, range(len(d))
            parts.append(d)
    meta = pd.concat(parts, ignore_index=True)
    meta["speaker_id"] = meta["speaker_id"].str.strip().str.upper()
    meta["sentence_id"] = meta["utt_id"].str.extract(r"(arctic_[ab]\d{4})", expand=False)
    meta = meta[meta["speaker_id"].isin(speakers)].dropna(subset=["sentence_id"])
    meta = meta.drop_duplicates(subset=["speaker_id", "sentence_id"])

    common = None
    for spk in speakers:
        ids = set(meta.loc[meta["speaker_id"] == spk, "sentence_id"])
        common = ids if common is None else common & ids
    pool = sorted(common - test_sids)
    n = args.n_train + args.n_val
    chosen = random.Random(args.seed).sample(pool, n)
    split = {s: ("train" if i < args.n_train else "val") for i, s in enumerate(chosen)}
    overlap = set(chosen) & test_sids
    print(f"[句子] 共有 {len(common)} 句, 去掉测试句后 {len(pool)} 句, 抽取 {n} 句 "
          f"(训练 {args.n_train} / 验证 {args.n_val}); 与测试句重叠: {len(overlap)} (应为 0)")

    need = meta[meta["sentence_id"].isin(chosen)]

    # --- 2. 母语加噪要用的底噪形状和 SNR 分布(取自 BWC/LXC 的测试集录音, 只用其噪声特性) ---
    profiles = {}
    for spk in NOISE_SOURCE:
        psds = [m01d.utterance_noise_psd(sf.read(p, dtype="float32")[0])
                for p in test_meta.loc[test_meta["speaker"] == spk, "raw_audio_path"]]
        profiles[spk] = np.mean(psds, axis=0)
    nf = pd.read_csv(args.noise_csv)
    snr_pool = nf[nf["speaker"].isin(NOISE_SOURCE) & (nf["snr_db"] < 60)]["snr_db"].values
    print(f"[底噪] 母语训练音频的目标 SNR 从 {len(snr_pool)} 个 BWC/LXC 实测值中抽取, "
          f"中位数 {np.median(snr_pool):.1f} dB")

    # --- 3. 下载 + (母语加噪) + 预处理 ---
    rows = []
    groups = list(need.groupby(["_file", "_rg"]))
    for gi, ((f, rg), sub) in enumerate(groups):
        audio = open_pf(f).read_row_group(rg, columns=["audio"]).column("audio").to_pylist()
        for r in sub.to_dict("records"):
            spk, sid = r["speaker_id"], r["sentence_id"]
            utt = f"{spk}_{sid}"
            raw_path = os.path.join(args.root, "raw", f"{utt}.wav").replace("\\", "/")
            wav, sr = sf.read(io.BytesIO(audio[r["_row"]]["bytes"]), dtype="float32")
            assert sr == SR
            tset = "native" if spk in TRAIN_SETS["native"] else "mandarin"
            tgt = np.nan
            if tset == "native":
                prof = NOISE_SOURCE[int(rng.integers(len(NOISE_SOURCE)))]
                tgt = float(rng.choice(snr_pool))
                wav, _ = m01d.mix_to_snr(wav, m01d.shaped_noise(len(wav), profiles[prof], rng), tgt)
            sf.write(raw_path, wav, SR)
            proc, _ = m01.process_one(raw_path, -23.0, 30.0, 7000.0)
            proc_path = os.path.join(args.root, "proc", f"{utt}.wav").replace("\\", "/")
            sf.write(proc_path, proc, SR)
            rows.append({"utt_id": utt, "speaker": spk, "train_set": tset, "split": split[sid],
                         "sentence_id": sid, "target_snr_db": tgt, "proc_path": proc_path})
        print(f"  已处理 row group {gi + 1}/{len(groups)}  (累计 {len(rows)} 条)")

    # --- 4. SpeechTokenizer 编码 ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    st = load_speechtokenizer(args.ckpt_dir, device)
    with torch.no_grad():
        for i, r in enumerate(rows):
            wav, _ = sf.read(r["proc_path"], dtype="float32")
            codes = st.encode(torch.from_numpy(wav)[None, None].to(device))  # [8, 1, T]
            cp = os.path.join(args.root, "codes", f"{r['utt_id']}.npy").replace("\\", "/")
            np.save(cp, codes[:, 0].cpu().numpy().astype(np.int16))
            r["codes_path"], r["n_frames"] = cp, int(codes.shape[-1])
            if (i + 1) % 400 == 0:
                print(f"  已编码 {i + 1}/{len(rows)}")

    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False, encoding="utf-8")
    print(f"\n[完成] {len(df)} 条写入 {args.out_csv}")
    print(df.groupby(["train_set", "split", "speaker"]).size().to_string())


if __name__ == "__main__":
    main()
