# -*- coding: utf-8 -*-
"""
阶段1 脚本 02a:正式跑 02 之前, 先"探路" —— 用 2 条音频确认两个 tokenizer 的接口和张量形状

为什么单独做这一步:交接文档里 02 的 API 调用都是凭记忆写的, 而且我已经看出两个会"静默出错"的地方:
    (1) transformers 的 EncodecModel.encode() 不传 bandwidth 时默认用最低档 1.5 kbps(只有 2 层码本);
    (2) quantizer.decode() 要求 codes 形状为 [n_q, B, T], 旧代码传成了 [1, n_q, T]。
这两种错都不会报错, 只会算出错误的 Lq。所以先打印所有形状、做一致性检查, 确认无误再批量跑。

本脚本做的事:
  EnCodec (facebook/encodec_24khz, 24 kHz 输入):
    - 编码器输出(连续特征)的形状
    - 直接调用 quantizer.encode(bandwidth=24) 得到的码本形状(应为 32 层)
    - 逐层累加解码, 打印前 1/2/4/8/16/32 层的相对量化误差(应单调下降)
    - 与库自带的 quantizer.decode()、model.encode() 两条路径做一致性比较
  SpeechTokenizer (fnlp/SpeechTokenizer, hubert_avg, 16 kHz 输入):
    - 自动下载 config 和 checkpoint 到 checkpoints/ (约 400 MB, 已在 .gitignore 里)
    - 同样打印形状、逐层相对误差, 并检查 encode 路径的一致性

用法:
    pip install speechtokenizer
    python scripts/02a_probe_models.py
"""
import argparse
import os

import numpy as np
import pandas as pd
import soundfile as sf
import torch

LAYERS_TO_SHOW = [1, 2, 4, 8, 16, 32]


def rel_err(e, q):
    """相对量化误差 = ||e - q||^2 / ||e||^2, 与特征本身的大小无关"""
    return float(((e - q) ** 2).sum() / (e ** 2).sum())


def load_wav(path, expect_sr, device):
    wav, sr = sf.read(path, dtype="float32")
    assert sr == expect_sr, f"{path}: 采样率 {sr}, 预期 {expect_sr}"
    return torch.from_numpy(wav)[None, None].to(device)  # [B=1, C=1, T]


# ---------------------------------------------------------------- EnCodec
@torch.no_grad()
def probe_encodec(model, path, device):
    x = load_wav(path, 24000, device)
    e = model.encoder(x)
    print(f"    输入 {tuple(x.shape)}  ->  编码器输出(连续特征) e: {tuple(e.shape)}  [B, D, T']")

    codes = model.quantizer.encode(e, bandwidth=24.0)
    print(f"    quantizer.encode(bandwidth=24) -> codes: {tuple(codes.shape)}  [n_q, B, T']")

    q = torch.zeros_like(e)
    errs = {}
    for i in range(codes.shape[0]):
        q = q + model.quantizer.layers[i].decode(codes[i])
        errs[i + 1] = rel_err(e, q)
    print("    前 k 层的相对误差: " + "  ".join(f"k={k}:{errs[k]:.4f}" for k in LAYERS_TO_SHOW if k in errs))

    q_lib = model.quantizer.decode(codes)
    print(f"    [一致性] 逐层累加 vs 库自带 quantizer.decode: 最大差 {float((q - q_lib).abs().max()):.2e} (应≈0)")

    try:
        enc = model.encode(x, bandwidth=24.0)
        ac = enc.audio_codes
        print(f"    [一致性] model.encode(bandwidth=24).audio_codes 形状: {tuple(ac.shape)}  [chunks, B, n_q, T']")
        same = torch.equal(ac[0].permute(1, 0, 2), codes)
        print(f"    [一致性] 与直接调用 quantizer.encode 的 codes 完全相同: {same}")
        enc_default = model.encode(x)
        print(f"    [提醒] model.encode() 不传 bandwidth 时的码本层数: {enc_default.audio_codes.shape[-2]}  <- 旧版 02 的 bug")
    except Exception as ex:
        print(f"    [一致性] model.encode 路径出错(不影响直接调用 quantizer 的做法): {ex}")
    return errs


# ---------------------------------------------------------------- SpeechTokenizer
def load_speechtokenizer(ckpt_dir, device):
    from huggingface_hub import hf_hub_download
    from speechtokenizer import SpeechTokenizer
    cfg = hf_hub_download("fnlp/SpeechTokenizer", "speechtokenizer_hubert_avg/config.json", local_dir=ckpt_dir)
    ckpt = hf_hub_download("fnlp/SpeechTokenizer", "speechtokenizer_hubert_avg/SpeechTokenizer.pt", local_dir=ckpt_dir)
    print(f"    config: {cfg}\n    ckpt:   {ckpt}")
    return SpeechTokenizer.load_from_checkpoint(cfg, ckpt).to(device).eval()


@torch.no_grad()
def probe_speechtokenizer(model, path, device):
    print(f"    sample_rate={getattr(model, 'sample_rate', '?')}  n_q={getattr(model, 'n_q', '?')}")
    x = load_wav(path, 16000, device)
    e = model.encoder(x)
    print(f"    输入 {tuple(x.shape)}  ->  编码器输出(连续特征) e: {tuple(e.shape)}")

    codes = model.encode(x)
    print(f"    model.encode -> codes: {tuple(codes.shape)}  [n_q, B, T']")
    codes2 = model.quantizer.encode(e)
    print(f"    [一致性] model.encode 与 quantizer.encode(encoder(x)) 完全相同: {torch.equal(codes, codes2)}")

    errs = {}
    for k in range(1, codes.shape[0] + 1):
        qk = model.quantizer.decode(codes[:k])
        if qk.shape[-1] != e.shape[-1]:
            print(f"    ⚠ k={k}: 量化特征长度 {qk.shape[-1]} 与连续特征长度 {e.shape[-1]} 不同")
        t = min(qk.shape[-1], e.shape[-1])
        errs[k] = rel_err(e[..., :t], qk[..., :t])
    print("    前 k 层的相对误差: " + "  ".join(f"k={k}:{errs[k]:.4f}" for k in LAYERS_TO_SHOW if k in errs))

    wav_rec = model.decode(codes)
    print(f"    完整解码得到的音频形状: {tuple(wav_rec.shape)}  (输入长度 {x.shape[-1]})")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="metadata/metadata_all_processed.csv")
    ap.add_argument("--sentence", default="arctic_a0014")
    ap.add_argument("--ckpt_dir", default="checkpoints/speechtokenizer")
    args = ap.parse_args()

    import transformers
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[环境] torch {torch.__version__} | transformers {transformers.__version__} | device {device}")
    try:
        import importlib.metadata as im
        print(f"[环境] speechtokenizer {im.version('speechtokenizer')}")
    except Exception:
        pass

    df = pd.read_csv(args.metadata)
    picks = df[(df["condition"] == "original") & (df["sentence_id"] == args.sentence)
               & (df["speaker"].isin(["BDL", "BWC"]))]

    print("\n========== EnCodec ==========")
    from transformers import EncodecModel
    enc = EncodecModel.from_pretrained("facebook/encodec_24khz").to(device).eval()
    print(f"    config.target_bandwidths = {enc.config.target_bandwidths}")
    for _, r in picks.iterrows():
        print(f"  -- {r['utt_id']}")
        probe_encodec(enc, r["proc_24k_path"], device)
    del enc
    torch.cuda.empty_cache()

    print("\n========== SpeechTokenizer ==========")
    st = load_speechtokenizer(args.ckpt_dir, device)
    for _, r in picks.iterrows():
        print(f"  -- {r['utt_id']}")
        probe_speechtokenizer(st, r["proc_16k_path"], device)

    print("\n[完成] 把以上全部输出贴回来")


if __name__ == "__main__":
    main()