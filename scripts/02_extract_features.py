# -*- coding: utf-8 -*-
"""
阶段1 脚本:提取连续特征 vs 离散化(量化)特征, 计算量化损失 Lq

同时跑两个 tokenizer 便于对照:
- EnCodec (facebook/encodec_24khz, 未做语义蒸馏, 通过 transformers 库调用)
- SpeechTokenizer (fnlp/SpeechTokenizer, 第1层做过WavLM语义蒸馏)

注意:
- EnCodec 用 24kHz 输入, SpeechTokenizer 用 16kHz 输入 (对应脚本01生成的两个版本)
- SpeechTokenizer 需要额外下载 config 和 checkpoint,见:
    https://github.com/ZhangXInFD/SpeechTokenizer
  如果 API 签名与下面代码略有出入(库更新较快),报错信息贴给我,我们再一起调整。

用法:
    pip install transformers torch torchaudio speechtokenizer
    python 02_extract_features.py \
        --metadata metadata_processed.csv \
        --st_config speechtokenizer_hubert_avg_config.json \
        --st_ckpt SpeechTokenizer.pt \
        --out_dir results/
"""
import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import soundfile as sf


def load_encodec():
    from transformers import EncodecModel
    model = EncodecModel.from_pretrained("facebook/encodec_24khz")
    model.eval()
    return model


@torch.no_grad()
def encodec_features(model, wav_path):
    wav, sr = sf.read(wav_path)
    assert sr == 24000, f"EnCodec需要24kHz输入,实际读到{sr}Hz"
    x = torch.tensor(wav, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # [1,1,T]

    # 连续特征 (量化前)
    continuous = model.encoder(x)  # [1, C, T']

    # 完整RVQ量化 -> 再解量化回连续空间, 用于计算 Lq
    encoded = model.encode(x)
    codes = encoded.audio_codes[0, 0]  # [n_q, T']  (具体字段名以你安装的transformers版本为准)
    quantized = model.quantizer.decode(codes.unsqueeze(0))  # [1, C, T']

    min_t = min(continuous.shape[-1], quantized.shape[-1])
    continuous = continuous[..., :min_t]
    quantized = quantized[..., :min_t]

    return continuous.squeeze(0), quantized.squeeze(0), codes.numpy()


def load_speechtokenizer(config_path, ckpt_path):
    from speechtokenizer import SpeechTokenizer
    model = SpeechTokenizer.load_from_checkpoint(config_path, ckpt_path)
    model.eval()
    return model


@torch.no_grad()
def speechtokenizer_features(model, wav_path):
    wav, sr = sf.read(wav_path)
    assert sr == 16000, f"SpeechTokenizer需要16kHz输入,实际读到{sr}Hz"
    x = torch.tensor(wav, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # [1,1,T]

    continuous = model.encoder(x)          # 量化前连续特征, 形状需按实际打印确认
    codes = model.encode(x)                # (n_q, 1, T')
    quantized = model.quantizer.decode(codes)  # 重新过一遍量化器解码

    min_t = min(continuous.shape[-1], quantized.shape[-1])
    continuous = continuous[..., :min_t]
    quantized = quantized[..., :min_t]

    return continuous.squeeze(0), quantized.squeeze(0), codes.squeeze(1).numpy()


def compute_lq(continuous, quantized):
    """逐帧MSE, 返回 (均值, 最大值)"""
    per_frame = F.mse_loss(continuous, quantized, reduction="none").mean(dim=0)  # [T']
    return float(per_frame.mean()), float(per_frame.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--st_config", required=True)
    ap.add_argument("--st_ckpt", required=True)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out_dir, "codes"), exist_ok=True)
    df = pd.read_csv(args.metadata)

    print("[加载模型] EnCodec ...")
    encodec_model = load_encodec()
    print("[加载模型] SpeechTokenizer ...")
    st_model = load_speechtokenizer(args.st_config, args.st_ckpt)

    records = []
    for i, row in df.iterrows():
        if pd.isna(row["proc_24k_path"]) or pd.isna(row["proc_16k_path"]):
            continue
        utt_id = row["utt_id"]

        try:
            cont, quant, codes = encodec_features(encodec_model, row["proc_24k_path"])
            lq_mean, lq_max = compute_lq(cont, quant)
            np.save(os.path.join(args.out_dir, "codes", f"{utt_id}_encodec.npy"), codes)
            records.append({
                "utt_id": utt_id, "speaker": row["speaker"], "group": row["group"],
                "l1": row["l1"], "sentence_id": row["sentence_id"],
                "tokenizer": "encodec", "Lq_mean": lq_mean, "Lq_max": lq_max,
            })
        except Exception as e:
            print(f"[EnCodec失败] {utt_id}: {e}")

        try:
            cont, quant, codes = speechtokenizer_features(st_model, row["proc_16k_path"])
            lq_mean, lq_max = compute_lq(cont, quant)
            np.save(os.path.join(args.out_dir, "codes", f"{utt_id}_speechtokenizer.npy"), codes)
            records.append({
                "utt_id": utt_id, "speaker": row["speaker"], "group": row["group"],
                "l1": row["l1"], "sentence_id": row["sentence_id"],
                "tokenizer": "speechtokenizer", "Lq_mean": lq_mean, "Lq_max": lq_max,
            })
        except Exception as e:
            print(f"[SpeechTokenizer失败] {utt_id}: {e}")

        if i % 20 == 0:
            print(f"  已处理 {i+1}/{len(df)}")

    out_df = pd.DataFrame(records)
    out_csv = os.path.join(args.out_dir, "Lq_per_utterance.csv")
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[完成] 写入 {out_csv}, 共 {len(out_df)} 条记录")


if __name__ == "__main__":
    main()
