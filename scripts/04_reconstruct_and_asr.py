# -*- coding: utf-8 -*-
"""
阶段2 脚本 04:只用前 k 层码本重建音频 -> Mel 距离 + Whisper 转写 -> ΔWER

为什么这样设计:
  阶段一证明了 SpeechTokenizer 在 L2 语音上的特征误差更大, 但"特征误差大"不等于"听写更差"。
  阶段二回答:误差落到哪几层、会不会真的伤害下游 ASR。
  Whisper 本身对口音就不中立(L2 原始音频的 WER 本来就更高), 所以核心指标是
      ΔWER = WER(只用前 k 层重建的音频) − WER(未经编解码的音频)
  同一条音频自己和自己比, Whisper 对口音的偏差被扣掉了。

覆盖的音频(1200 条, 都来自 01 处理后的 16 kHz 版本):
  l2              L2 四人原始 (400)
  native_clean    母语四人原始 (400)
  native_matched  母语四人 + 匹配噪声 (400)   <- 和 l2 比才是"口音"对比
重建档位:
  EnCodec          k = 1, 2, 4, 8, 16, 32
  SpeechTokenizer  k = 1, 2, 4, 8
直接读取 02 保存的码本(results/codes/), 不重新编码。

分三个阶段, 可以分开跑, 中途中断后再跑会跳过已完成的部分:
  --phase recon     重建音频, 存成 16 kHz wav (约 1.5 GB), 同时算 log-Mel L1 距离
  --phase asr       whisper-small 转写原始音频和所有重建音频(约 1.3 万条)
  --phase summary   算 WER / ΔWER, 打印汇总表
  --phase all       三步依次全跑(默认)

输出:
  data/recon/<tokenizer>/k<k>/<utt_id>.wav
  results/recon_index.csv      每条重建音频的路径和 Mel 距离
  results/asr_raw.csv          每条转写结果(原文), 边跑边追加
  results/asr_per_item.csv     每条的错误词数、参考词数
  results/wer_summary.csv      按 tokenizer x k x 组 汇总的 WER 和 ΔWER

用法:
    python scripts/04_reconstruct_and_asr.py --limit 10      # 先小规模试跑
    python scripts/04_reconstruct_and_asr.py                 # 全量
"""
import argparse
import os
import re
import time

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch

KS = {"encodec": [1, 2, 4, 8, 16, 32], "speechtokenizer": [1, 2, 4, 8]}
SR = 16000


def cell_of(r):
    if r["condition"] == "matched":
        return "native_matched"
    return "native_clean" if r["group"] == "native" else "l2"


def select_rows(meta_csv, limit):
    df = pd.read_csv(meta_csv)
    df = df[df["condition"].isin(["original", "matched"])].copy()
    df["cell"] = df.apply(cell_of, axis=1)
    if limit:
        # 试跑时每个组各取几条, 保证三组都覆盖到
        df = df.groupby("cell", group_keys=False).head(limit)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- 阶段 A:重建
def logmel(wav):
    m = librosa.feature.melspectrogram(y=wav, sr=SR, n_fft=400, hop_length=160, n_mels=80)
    return np.log(m + 1e-5)


def fit_length(wav, n):
    return wav[:n] if len(wav) >= n else np.pad(wav, (0, n - len(wav)))


def load_codec(name, ckpt_dir, device):
    if name == "encodec":
        from transformers import EncodecModel
        return EncodecModel.from_pretrained("facebook/encodec_24khz").to(device).eval()
    from speechtokenizer import SpeechTokenizer
    d = os.path.join(ckpt_dir, "speechtokenizer_hubert_avg")
    return SpeechTokenizer.load_from_checkpoint(
        os.path.join(d, "config.json"), os.path.join(d, "SpeechTokenizer.pt")).to(device).eval()


@torch.no_grad()
def decode_first_k(name, model, codes, k):
    """codes: LongTensor [n_q, 1, T] -> 16 kHz 波形 (numpy)"""
    if name == "encodec":
        q = model.quantizer.decode(codes[:k])        # [1, 128, T]
        wav = model.decoder(q)[0, 0].float().cpu().numpy()  # 24 kHz
        return librosa.resample(wav, orig_sr=24000, target_sr=SR)
    wav = model.decode(codes[:k])[0, 0].float().cpu().numpy()  # 16 kHz
    return wav


def phase_recon(rows, args, device):
    index = []
    for name, ks in KS.items():
        print(f"\n[重建] {name}  k={ks}")
        model = load_codec(name, args.ckpt_dir, device)
        t0 = time.time()
        for i, r in enumerate(rows.to_dict("records")):
            ref, sr = sf.read(r["proc_16k_path"], dtype="float32")
            assert sr == SR
            ref_mel = logmel(ref)
            codes = None
            for k in ks:
                out = os.path.join(args.recon_dir, name, f"k{k}", f"{r['utt_id']}.wav").replace("\\", "/")
                if os.path.exists(out) and not args.overwrite:
                    wav, _ = sf.read(out, dtype="float32")
                else:
                    if codes is None:
                        c = np.load(os.path.join(args.codes_dir, name, f"{r['utt_id']}.npy")).astype(np.int64)
                        codes = torch.from_numpy(c)[:, None, :].to(device)
                    wav = fit_length(decode_first_k(name, model, codes, k), len(ref))
                    peak = np.abs(wav).max()
                    if peak > 0.999:
                        wav = wav / peak * 0.999
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    sf.write(out, wav, SR)
                mel_l1 = float(np.abs(logmel(wav) - ref_mel).mean())
                index.append({"utt_id": r["utt_id"], "tokenizer": name, "k": k,
                              "recon_path": out, "mel_l1": mel_l1})
            if (i + 1) % 100 == 0:
                print(f"    {i + 1}/{len(rows)}  ({time.time() - t0:.0f}s)")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    idx = pd.DataFrame(index)
    idx.to_csv(args.recon_index, index=False, encoding="utf-8")
    print(f"[重建完成] {len(idx)} 条 -> {args.recon_index}")


# ---------------------------------------------------------------- 阶段 B:Whisper 转写
def phase_asr(rows, args, device):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    idx = pd.read_csv(args.recon_index)
    idx = idx[idx["utt_id"].isin(rows["utt_id"])]
    items = [{"utt_id": r["utt_id"], "tokenizer": "orig", "k": 0, "path": r["proc_16k_path"]}
             for r in rows.to_dict("records")]
    items += [{"utt_id": r["utt_id"], "tokenizer": r["tokenizer"], "k": int(r["k"]), "path": r["recon_path"]}
              for r in idx.to_dict("records")]
    todo = pd.DataFrame(items)

    done_keys = set()
    if os.path.exists(args.asr_raw):
        done = pd.read_csv(args.asr_raw)
        done_keys = set(zip(done["utt_id"], done["tokenizer"], done["k"].astype(int)))
    todo = todo[[(u, t, k) not in done_keys for u, t, k in zip(todo["utt_id"], todo["tokenizer"], todo["k"])]]
    print(f"\n[转写] 共 {len(items)} 条, 已完成 {len(done_keys)}, 本次要跑 {len(todo)}")
    if todo.empty:
        return

    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = WhisperProcessor.from_pretrained(args.whisper)
    model = WhisperForConditionalGeneration.from_pretrained(args.whisper, torch_dtype=dtype).to(device).eval()

    # 按音频时长排序再分批, 减少补零浪费
    todo = todo.assign(_n=[sf.info(p).frames for p in todo["path"]]).sort_values("_n")
    recs = todo.to_dict("records")
    t0 = time.time()
    header = not os.path.exists(args.asr_raw)
    for b in range(0, len(recs), args.batch_size):
        batch = recs[b:b + args.batch_size]
        audio = [sf.read(x["path"], dtype="float32")[0] for x in batch]
        enc = processor(audio, sampling_rate=SR, return_tensors="pt", return_attention_mask=True)
        feats = enc.input_features.to(device, dtype)
        with torch.no_grad():
            ids = model.generate(feats, attention_mask=enc.attention_mask.to(device),
                                 language="en", task="transcribe")
        texts = processor.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        out = pd.DataFrame([{"utt_id": x["utt_id"], "tokenizer": x["tokenizer"], "k": x["k"],
                             "hyp": t.strip()} for x, t in zip(batch, texts)])
        out.to_csv(args.asr_raw, mode="a", header=header, index=False, encoding="utf-8")
        header = False
        n = b + len(batch)
        if (b // args.batch_size) % 50 == 0 or n == len(recs):
            el = time.time() - t0
            print(f"    {n}/{len(recs)}  ({el:.0f}s, 预计剩余 {el / n * (len(recs) - n) / 60:.1f} 分钟)")


# ---------------------------------------------------------------- 阶段 C:WER
_basic_norm_re = re.compile(r"[^a-z0-9' ]+")


def make_normalizer(whisper_name):
    """优先用 Whisper 官方的英文归一化(数字、缩写、英美拼写统一), 失败则用简单版"""
    try:
        from transformers import WhisperTokenizer
        tok = WhisperTokenizer.from_pretrained(whisper_name)
        tok.normalize("Test, 123.")
        print("[归一化] 使用 Whisper EnglishTextNormalizer")
        return tok.normalize
    except Exception as ex:
        print(f"[归一化] Whisper 归一化不可用({ex}), 改用简单版:小写+去标点")
        return lambda s: " ".join(_basic_norm_re.sub(" ", str(s).lower()).split())


def word_errors(ref, hyp):
    """词级编辑距离 = 替换 + 删除 + 插入"""
    r, h = ref.split(), hyp.split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)], len(r)


def phase_summary(rows, args):
    norm = make_normalizer(args.whisper)
    asr = pd.read_csv(args.asr_raw).drop_duplicates(["utt_id", "tokenizer", "k"], keep="last")
    asr = asr.merge(rows[["utt_id", "speaker", "group", "l1", "sentence_id", "cell", "text"]], on="utt_id")
    asr["hyp"] = asr["hyp"].fillna("")
    errs = [word_errors(norm(t), norm(h)) for t, h in zip(asr["text"], asr["hyp"])]
    asr["n_err"], asr["n_ref"] = zip(*errs)

    if os.path.exists(args.recon_index):
        mel = pd.read_csv(args.recon_index)[["utt_id", "tokenizer", "k", "mel_l1"]]
        asr = asr.merge(mel, on=["utt_id", "tokenizer", "k"], how="left")
    asr.to_csv(args.asr_items, index=False, encoding="utf-8")

    # 每个 cell 的原始音频 WER, 作为 ΔWER 的基线
    orig = asr[asr["tokenizer"] == "orig"]
    tot = orig.groupby("cell")[["n_err", "n_ref"]].sum()
    base = tot["n_err"] / tot["n_ref"]

    summ = []
    for (tok, k, cell), g in asr[asr["tokenizer"] != "orig"].groupby(["tokenizer", "k", "cell"]):
        wer = g["n_err"].sum() / g["n_ref"].sum()
        summ.append({"tokenizer": tok, "k": k, "cell": cell, "n": len(g),
                     "wer": wer, "wer_orig": base[cell], "delta_wer": wer - base[cell],
                     "mel_l1": g["mel_l1"].median() if "mel_l1" in g else np.nan})
    summ = pd.DataFrame(summ)
    summ.to_csv(args.wer_summary, index=False, encoding="utf-8")

    print("\n[原始音频 WER] (未经编解码, Whisper 自身对各组的表现)")
    print((base * 100).round(2).to_string())
    for tok in summ["tokenizer"].unique():
        s = summ[summ["tokenizer"] == tok]
        print(f"\n===== {tok}:ΔWER(百分点) =====")
        print((s.pivot(index="k", columns="cell", values="delta_wer") * 100).round(2).to_string())
        print(f"----- {tok}:Mel L1 距离(中位数) -----")
        print(s.pivot(index="k", columns="cell", values="mel_l1").round(3).to_string())

    # 抽一句看看转写长什么样
    spk_pick = [rows.loc[rows["cell"] == "native_clean", "speaker"].iloc[0],
                rows.loc[rows["cell"] == "l2", "speaker"].iloc[0]]
    sid = asr.loc[asr["speaker"] == spk_pick[1], "sentence_id"].iloc[0]
    ex = asr[(asr["sentence_id"] == sid) & (asr["speaker"].isin(spk_pick))
             & (asr["k"].isin([0, 1, 8])) & (asr["cell"] != "native_matched")]
    print(f"\n[示例] {sid}: {ex['text'].iloc[0]}")
    print(ex[["speaker", "tokenizer", "k", "hyp"]].sort_values(["speaker", "tokenizer", "k"]).to_string(index=False))
    print(f"\n[完成] {args.wer_summary}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "recon", "asr", "summary"])
    ap.add_argument("--metadata", default="metadata/metadata_all_processed.csv")
    ap.add_argument("--codes_dir", default="results/codes")
    ap.add_argument("--ckpt_dir", default="checkpoints/speechtokenizer")
    ap.add_argument("--recon_dir", default="data/recon")
    ap.add_argument("--recon_index", default="results/recon_index.csv")
    ap.add_argument("--asr_raw", default="results/asr_raw.csv")
    ap.add_argument("--asr_items", default="results/asr_per_item.csv")
    ap.add_argument("--wer_summary", default="results/wer_summary.csv")
    ap.add_argument("--whisper", default="openai/whisper-small")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="试跑:每组只取前 N 条")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.limit:  # 试跑的输出单独放, 不污染正式结果
        for a in ["recon_index", "asr_raw", "asr_items", "wer_summary"]:
            setattr(args, a, getattr(args, a).replace(".csv", "_trial.csv"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = select_rows(args.metadata, args.limit)
    print(f"[开始] {len(rows)} 条音频: {rows['cell'].value_counts().to_dict()}, device={device}")

    if args.phase in ("all", "recon"):
        phase_recon(rows, args, device)
    if args.phase in ("all", "asr"):
        phase_asr(rows, args, device)
    if args.phase in ("all", "summary"):
        phase_summary(rows, args)


if __name__ == "__main__":
    main()