# -*- coding: utf-8 -*-
"""
阶段0 脚本 00b:从 HF 镜像 changelinglab/cmul2arctic-l1cls 抽取实验用音频, 生成 metadata.csv

根据 00a 的检查结果(2026-12-05)写成:
    - 字段: audio / corpus / l1_label / speaker_id(大写) / utt_id(= arctic_a0001 这种句子编号)
    - L1 标签: en / zh / hi ...
    - 所有音频都是 16 kHz WAV(镜像已把 L2-ARCTIC 的 44.1 kHz 降到 16 kHz)
    - 镜像里没有文本字段 -> 文本另外读取(见 load_texts)

说话人(8 位):
    母语主组   BDL(M) SLT(F)          CMU ARCTIC
    母语对照组 RMS(M) CLB(F)          CMU ARCTIC, 用来测"母语人之间"的噪声地板
    非母语组   BWC(M) LXC(F) 中文背景; ASI(M) TNI(F) 印地语背景   L2-ARCTIC

只下载包含目标说话人的 row group 的音频列, 不会把整个数据集拉下来。

用法:
    python scripts/00b_prepare_metadata_from_hf.py --n_sentences 100
    # 如果已经手动下载了 cmuarctic.data:
    python scripts/00b_prepare_metadata_from_hf.py --n_sentences 100 --text_file data/cmuarctic.data
"""
import argparse
import io
import os
import random
import re

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, HfFileSystem

REPO = "changelinglab/cmul2arctic-l1cls"
TEXT_FALLBACK_REPO = "MikhailT/cmu-arctic"  # 纯 CMU ARCTIC 镜像, 可能带文本, 没核实过
META_COLS = ["corpus", "l1_label", "speaker_id", "utt_id"]
SID_RE = re.compile(r"arctic_[ab]\d{4}")

SPEAKERS = {
    #       group        subset     l1          gender  期望的 l1_label
    "BDL": ("native",    "main",    "English",  "M",    "en"),
    "SLT": ("native",    "main",    "English",  "F",    "en"),
    "RMS": ("native",    "control", "English",  "M",    "en"),
    "CLB": ("native",    "control", "English",  "F",    "en"),
    "BWC": ("nonnative", "main",    "Mandarin", "M",    "zh"),
    "LXC": ("nonnative", "main",    "Mandarin", "F",    "zh"),
    "ASI": ("nonnative", "main",    "Hindi",    "M",    "hi"),
    "TNI": ("nonnative", "main",    "Hindi",    "F",    "hi"),
}


# ---------------------------------------------------------------- 文本
def parse_festival(path):
    """解析 cmuarctic.data:  ( arctic_a0001 "Author of the danger trail, Philip Steels, etc." )"""
    pat = re.compile(r'\(\s*(arctic_[ab]\d{4})\s+"(.*)"\s*\)')
    out = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pat.search(line)
            if m:
                out[m.group(1)] = m.group(2).strip()
    return out


def texts_from_hf_fallback(api, fs):
    """尝试从纯 CMU ARCTIC 镜像里找文本列。找不到就返回空字典, 不报错。"""
    try:
        files = sorted(f for f in api.list_repo_files(TEXT_FALLBACK_REPO, repo_type="dataset")
                       if f.endswith(".parquet"))
        if not files:
            return {}
        pf = pq.ParquetFile(fs.open(f"datasets/{TEXT_FALLBACK_REPO}/{files[0]}", "rb"))
        str_cols = [fld.name for fld in pf.schema_arrow if pa.types.is_string(fld.type)]
        text_cols = [c for c in str_cols if any(k in c.lower() for k in ["text", "transcript", "sentence", "prompt"])]
        if not text_cols:
            print(f"    [文本兜底] {TEXT_FALLBACK_REPO} 里没有文本列, 字段为 {pf.schema_arrow.names}")
            return {}
        d = pf.read(columns=str_cols).to_pandas()
        # 该镜像的 file 列形如 "aew-a0001.wav" -> 句子编号 arctic_a0001
        # 只在非文本列里找编号, 避免误匹配到句子内容
        id_cols = [c for c in str_cols if c not in text_cols]
        short_re = re.compile(r"(?:^|[^a-z0-9])([ab]\d{4})(?:[^0-9]|$)")
        out = {}
        for _, row in d.iterrows():
            sid = None
            for c in id_cols:
                v = str(row[c])
                m = SID_RE.search(v)
                if m:
                    sid = m.group(0)
                    break
                m = short_re.search(v)
                if m:
                    sid = "arctic_" + m.group(1)
                    break
            if sid and sid not in out:
                out[sid] = str(row[text_cols[0]]).strip()
        print(f"    [文本兜底] 从 {TEXT_FALLBACK_REPO}/{files[0]} 的列 `{text_cols[0]}` 取到 {len(out)} 句")
        return out
    except Exception as e:
        print(f"    [文本兜底] 失败: {e}")
        return {}


def load_texts(text_file, api, fs):
    if text_file and os.path.exists(text_file):
        texts = parse_festival(text_file)
        print(f"[文本] 从 {text_file} 解析出 {len(texts)} 句")
    else:
        print("[文本] 没有提供 --text_file, 尝试 HF 兜底 ...")
        texts = texts_from_hf_fallback(api, fs)
    for k in list(texts)[:3]:
        print(f"    {k}: {texts[k]}")
    if not texts:
        print("[文本] ⚠ 没拿到文本。阶段一不需要文本, 可以先继续; 阶段二算 WER 前必须补上。")
    return texts


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_sentences", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--audio_dir", default="data/raw_audio")
    ap.add_argument("--out", default="metadata/metadata.csv")
    ap.add_argument("--text_file", default="data/cmuarctic.data")
    args = ap.parse_args()

    os.makedirs(args.audio_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    api, fs = HfApi(), HfFileSystem()

    files = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet"))

    def open_pf(path):
        return pq.ParquetFile(fs.open(f"datasets/{REPO}/{path}", "rb"))

    # --- 1. 读元数据, 同时记下每一行在哪个文件/哪个 row group/第几行 ---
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
    meta = meta[meta["speaker_id"].isin(SPEAKERS)].dropna(subset=["sentence_id"])
    meta = meta.drop_duplicates(subset=["speaker_id", "sentence_id"])
    print(f"[元数据] 8 位目标说话人共 {len(meta)} 条")

    # 自检: L1 标签是否和预期一致
    for spk, (*_, exp_l1) in SPEAKERS.items():
        got = set(meta.loc[meta["speaker_id"] == spk, "l1_label"])
        flag = "OK" if got == {exp_l1} else "⚠ 不一致"
        print(f"    {spk}: l1_label={got} 期望={exp_l1} {flag}")

    # --- 2. 8 位说话人共有的句子, 随机抽 n 句 ---
    common = None
    for spk in SPEAKERS:
        ids = set(meta.loc[meta["speaker_id"] == spk, "sentence_id"])
        common = ids if common is None else common & ids
    print(f"[交集] 8 位说话人共有 {len(common)} 句")
    if len(common) < args.n_sentences:
        raise RuntimeError(f"共有句子只有 {len(common)} 句, 少于 --n_sentences={args.n_sentences}")
    selected = sorted(random.Random(args.seed).sample(sorted(common), args.n_sentences))
    print(f"[抽样] seed={args.seed}, 抽出 {len(selected)} 句, 前 5 句: {selected[:5]}")

    need = meta[meta["sentence_id"].isin(selected)]

    # --- 3. 只下载需要的 row group 的音频列, 写成 wav ---
    rows = []
    groups = list(need.groupby(["_file", "_rg"]))
    for gi, ((f, rg), sub) in enumerate(groups):
        audio = open_pf(f).read_row_group(rg, columns=["audio"]).column("audio").to_pylist()
        for _, r in sub.iterrows():
            spk, sid = r["speaker_id"], r["sentence_id"]
            utt_id = f"{spk}_{sid}"
            raw = audio[r["_row"]]["bytes"]
            info = sf.info(io.BytesIO(raw))
            if info.samplerate != 16000:
                print(f"    ⚠ {utt_id} 采样率是 {info.samplerate}, 不是 16000")
            path = os.path.join(args.audio_dir, f"{utt_id}.wav")
            with open(path, "wb") as fh:
                fh.write(raw)
            group, subset, l1, gender, _ = SPEAKERS[spk]
            rows.append({
                "utt_id": utt_id, "speaker": spk, "group": group, "subset": subset,
                "l1": l1, "gender": gender, "sentence_id": sid,
                "raw_audio_path": path.replace("\\", "/"),
                "sr": info.samplerate, "duration_s": round(info.duration, 3),
            })
        print(f"  已处理 row group {gi + 1}/{len(groups)} ({f} #{rg})")

    # --- 4. 文本 ---
    texts = load_texts(args.text_file, api, fs)

    df = pd.DataFrame(rows).sort_values(["speaker", "sentence_id"]).reset_index(drop=True)
    df["text"] = df["sentence_id"].map(texts).fillna("")
    df.to_csv(args.out, index=False, encoding="utf-8")

    print(f"\n[完成] 共 {len(df)} 条写入 {args.out}, 音频在 {args.audio_dir}/")
    print(df.groupby(["group", "subset", "l1", "speaker"]).agg(
        n=("utt_id", "size"), mean_dur_s=("duration_s", "mean")).round(2))
    print(f"\n[采样率] {df['sr'].value_counts().to_dict()}")
    print(f"[文本] 有文本的条数: {(df['text'] != '').sum()}/{len(df)}")


if __name__ == "__main__":
    main()