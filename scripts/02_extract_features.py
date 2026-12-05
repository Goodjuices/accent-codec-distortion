# -*- coding: utf-8 -*-
"""
阶段1 脚本 02:对每条音频计算量化损失 Lq(连续特征 vs RVQ 量化后特征), 按层记录

重写说明(2026-12-05, 基于 02a 探路的实测结果):
  EnCodec  facebook/encodec_24khz (transformers 5.x)
      连续特征 e = model.encoder(x)                       [1, 128, T'] 75 帧/秒
      码本     = model.quantizer.encode(e, bandwidth=24.0)  [32, 1, T']  <- 必须传 bandwidth,
                 否则默认 1.5 kbps 只有 2 层(旧版 02 的 bug)
      前 k 层  = 逐层累加 model.quantizer.layers[i].decode(codes[i])
  SpeechTokenizer  fnlp/SpeechTokenizer hubert_avg (speechtokenizer 1.0.1)
      连续特征 e = model.encoder(x)                       [1, 1024, T'] 50 帧/秒
      码本     = model.quantizer.encode(e)                [8, 1, T']
      前 k 层  = model.quantizer.decode(codes[:k])
  02a 已确认:两条路径与库自带的 encode/decode 完全一致, 量化特征与连续特征帧数相同。

记录的指标(每条音频 x 每个 tokenizer 一行):
  rel_full       相对量化误差 ||e-q||^2 / ||e||^2, 用全部层   <- 主指标 Lq
  mse_full       绝对 MSE(旧版的定义, 受特征整体大小影响, 仅作参考)
  feat_power     ||e||^2 / 元素数, 连续特征的平均能量(用来解释 mse 和 rel 的差别)
  rel_k1 ...     只用前 k 层时的相对误差(EnCodec k=1..32, SpeechTokenizer k=1..8)
  n_frames       帧数

输入:  metadata/metadata_all_processed.csv  (2800 条: original + 各加噪条件)
输出:  results/lq_per_utterance.csv
       results/codes/<tokenizer>/<utt_id>.npy  (int16 码本, 默认保存, 已在 .gitignore 中)

用法:
    python scripts/02_extract_features.py
    python scripts/02_extract_features.py --limit 20     # 先小规模试跑
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch

KEEP_COLS = ["utt_id", "speaker", "group", "subset", "l1", "gender", "sentence_id",
             "condition", "noise_profile", "achieved_snr_db", "dur_trim_s"]


def load_wav(path, expect_sr, device):
    wav, sr = sf.read(path, dtype="float32")
    assert sr == expect_sr, f"{path}: 采样率 {sr}, 预期 {expect_sr}"
    return torch.from_numpy(wav)[None, None].to(device)


def metrics_from_cumulative(e, q_list):
    """e: [1, D, T];  q_list[k-1] = 前 k 层的量化特征"""
    e2 = float((e ** 2).sum())
    out = {"n_frames": int(e.shape[-1]), "feat_power": e2 / e.numel()}
    for k, q in enumerate(q_list, start=1):
        out[f"rel_k{k}"] = float(((e - q) ** 2).sum()) / e2
    q_full = q_list[-1]
    out["rel_full"] = out[f"rel_k{len(q_list)}"]
    out["mse_full"] = float(((e - q_full) ** 2).mean())
    return out


# ---------------------------------------------------------------- EnCodec
def load_encodec(device):
    from transformers import EncodecModel
    return EncodecModel.from_pretrained("facebook/encodec_24khz").to(device).eval()


@torch.no_grad()
def run_encodec(model, path, device):
    x = load_wav(path, 24000, device)
    e = model.encoder(x)
    codes = model.quantizer.encode(e, bandwidth=24.0)  # [32, 1, T']
    q = torch.zeros_like(e)
    q_list = []
    for i in range(codes.shape[0]):
        q = q + model.quantizer.layers[i].decode(codes[i])
        q_list.append(q.clone())
    return metrics_from_cumulative(e, q_list), codes[:, 0].cpu().numpy().astype(np.int16)


# ---------------------------------------------------------------- SpeechTokenizer
def load_speechtokenizer(ckpt_dir, device):
    from speechtokenizer import SpeechTokenizer
    d = os.path.join(ckpt_dir, "speechtokenizer_hubert_avg")
    return SpeechTokenizer.load_from_checkpoint(
        os.path.join(d, "config.json"), os.path.join(d, "SpeechTokenizer.pt")).to(device).eval()


@torch.no_grad()
def run_speechtokenizer(model, path, device):
    x = load_wav(path, 16000, device)
    e = model.encoder(x)
    codes = model.quantizer.encode(e)  # [8, 1, T']
    q_list = []
    for k in range(1, codes.shape[0] + 1):
        q = model.quantizer.decode(codes[:k])
        t = min(q.shape[-1], e.shape[-1])
        q_list.append(q[..., :t])
    e = e[..., :q_list[0].shape[-1]]
    return metrics_from_cumulative(e, q_list), codes[:, 0].cpu().numpy().astype(np.int16)


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="metadata/metadata_all_processed.csv")
    ap.add_argument("--ckpt_dir", default="checkpoints/speechtokenizer")
    ap.add_argument("--out_csv", default="results/lq_per_utterance.csv")
    ap.add_argument("--codes_dir", default="results/codes")
    ap.add_argument("--no_save_codes", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条, 用于试跑")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(args.metadata)
    if args.limit:
        df = df.head(args.limit)
    keep = [c for c in KEEP_COLS if c in df.columns]
    print(f"[开始] {len(df)} 条音频, device={device}")

    tokenizers = [
        ("encodec", load_encodec, run_encodec, "proc_24k_path"),
        ("speechtokenizer", lambda d: load_speechtokenizer(args.ckpt_dir, d), run_speechtokenizer, "proc_16k_path"),
    ]

    records = []
    for name, loader, runner, path_col in tokenizers:
        print(f"\n[加载] {name}")
        model = loader(device)
        cdir = os.path.join(args.codes_dir, name)
        os.makedirs(cdir, exist_ok=True)
        t0, n_fail = time.time(), 0
        for i, r in enumerate(df.to_dict("records")):
            try:
                m, codes = runner(model, r[path_col], device)
            except Exception as ex:
                n_fail += 1
                print(f"    [失败] {r['utt_id']}: {ex}")
                continue
            if not args.no_save_codes:
                np.save(os.path.join(cdir, f"{r['utt_id']}.npy"), codes)
            records.append({**{c: r[c] for c in keep}, "tokenizer": name, **m})
            if (i + 1) % 200 == 0:
                print(f"    {i + 1}/{len(df)}  ({time.time() - t0:.0f}s)")
        print(f"    完成 {len(df) - n_fail}/{len(df)}, 失败 {n_fail}, 用时 {time.time() - t0:.0f}s")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    out = pd.DataFrame(records)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    out.to_csv(args.out_csv, index=False, encoding="utf-8")
    print(f"\n[完成] {len(out)} 行写入 {args.out_csv}")

    # 快速一览(不做检验, 只看方向; 正式统计在 03)
    out["cell"] = np.where(out["condition"] == "original",
                           out["group"] + "-" + out["subset"] + "-original",
                           "native-" + out["condition"])
    print("\n[一览] rel_full 的中位数 (主指标 Lq)")
    print(out.pivot_table(index="cell", columns="tokenizer", values="rel_full", aggfunc="median").round(4).to_string())
    print("\n[一览] 只用第 1 层时 rel_k1 的中位数")
    print(out.pivot_table(index="cell", columns="tokenizer", values="rel_k1", aggfunc="median").round(4).to_string())


if __name__ == "__main__":
    main()