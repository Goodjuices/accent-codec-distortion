# -*- coding: utf-8 -*-
"""
阶段0 脚本 00a:核实 HuggingFace 镜像数据集的真实内容(只看,不下载全量)

目的:交接文档里关于镜像 changelinglab/cmul2arctic-l1cls 的几个假设都没验证过:
    1. 有没有 bdl / slt / BWC / LXC / ASI / TNI 这六位说话人
    2. L1 标签的真实取值
    3. 有没有自带的文本(转写)字段
    4. 音频采样率 —— 是否已被统一重采样(这决定"录音带宽混淆"有多严重)
本脚本只读取非音频列(几 MB),并从每个 parquet 文件里抽 1 条音频看采样率,
不会把几个 GB 的音频全下载下来。

用法:
    pip install huggingface_hub pyarrow pandas soundfile
    python 00a_inspect_hf_dataset.py
"""
import io
import re

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, HfFileSystem

REPO = "changelinglab/cmul2arctic-l1cls"
TARGET_SPEAKERS = ["bdl", "slt", "bwc", "lxc", "asi", "tni"]  # 统一用小写比较
SPEAKER_COL_CANDIDATES = ["speaker_id", "speaker", "spk", "spk_id"]
UTT_PATTERN = re.compile(r"arctic_[ab]\d{4}")  # 从 utt_id 里抽出标准句子编号


def struct_field_names(t):
    return [t.field(i).name for i in range(t.num_fields)]


def main():
    api = HfApi()
    fs = HfFileSystem()

    # --- 1. 列出所有 parquet 文件 ---
    files = sorted(
        f for f in api.list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet")
    )
    print(f"[文件] 共 {len(files)} 个 parquet 文件")
    for f in files[:10]:
        print("    ", f)
    if len(files) > 10:
        print("     ...")
    if not files:
        print("[错误] 没找到 parquet 文件,把上面的输出贴给我")
        return

    def open_pf(path):
        return pq.ParquetFile(fs.open(f"datasets/{REPO}/{path}", "rb"))

    # --- 2. 看字段结构 ---
    schema = open_pf(files[0]).schema_arrow
    print("\n[字段结构]")
    print(schema)

    # 音频列 = 含 bytes 子字段的 struct 列(HF Audio 特征的存储方式)
    audio_cols = [
        fld.name for fld in schema
        if pa.types.is_struct(fld.type) and "bytes" in struct_field_names(fld.type)
    ]
    meta_cols = [n for n in schema.names if n not in audio_cols]
    print(f"\n[自检] 音频列: {audio_cols}")
    print(f"[自检] 元数据列: {meta_cols}")

    # --- 3. 只读元数据列(不下载音频) ---
    dfs = []
    for f in files:
        d = open_pf(f).read(columns=meta_cols).to_pandas()
        d["_file"] = f
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    print(f"\n[总行数] {len(df)}")
    print("\n[前 5 行]")
    print(df.head().to_string())

    # 所有低基数字段(说话人、语料来源、L1 标签、split 等)都打印取值分布
    for c in meta_cols:
        if df[c].dtype == object and df[c].nunique() <= 60:
            print(f"\n[自检] 字段 `{c}` 的取值分布:")
            print(df[c].value_counts().to_string())

    # --- 4. 文本字段 ---
    text_cols = [c for c in meta_cols if any(k in c.lower() for k in ["text", "transcript", "sentence", "prompt"])]
    if text_cols:
        print(f"\n[自检] 发现可能的文本字段: {text_cols}")
        print(df[text_cols].head(3).to_string())
    else:
        print("\n[自检] 没有发现文本字段 -> 需要另找 CMU ARCTIC 的句子文本")

    # --- 5. 六位目标说话人的句子交集 ---
    spk_col = next((c for c in SPEAKER_COL_CANDIDATES if c in df.columns), None)
    utt_col = "utt_id" if "utt_id" in df.columns else None
    if spk_col is None or utt_col is None:
        print(f"\n[警告] 没找到说话人列或 utt_id 列(spk_col={spk_col}, utt_col={utt_col}),跳过交集计算")
    else:
        df["_spk"] = df[spk_col].astype(str).str.lower()
        df["_sid"] = df[utt_col].astype(str).str.extract(r"(arctic_[ab]\d{4})", expand=False)
        print(f"\n[自检] utt_id 示例: {df[utt_col].head(3).tolist()} -> 抽出句子编号: {df['_sid'].head(3).tolist()}")
        common = None
        for spk in TARGET_SPEAKERS:
            ids = set(df.loc[df["_spk"] == spk, "_sid"].dropna())
            print(f"    说话人 {spk}: {len(ids)} 句")
            if ids:
                common = ids if common is None else common & ids
        print(f"[交集] 六位说话人(存在的那些)共有的句子数: {0 if common is None else len(common)}")

    # --- 6. 采样率:每个文件抽第 1 条音频(最多看 30 个文件) ---
    if audio_cols:
        acol = audio_cols[0]
        print(f"\n[采样率抽查] (每个文件第 1 条)")
        for f in files[:30]:
            pf = open_pf(f)
            cols = [acol] + ([spk_col] if spk_col else [])
            batch = next(pf.iter_batches(batch_size=1, columns=cols))
            row = batch.to_pylist()[0]
            audio_bytes = row[acol].get("bytes")
            spk = row.get(spk_col, "?") if spk_col else "?"
            if audio_bytes is None:
                print(f"    {f}: 音频没有内嵌 bytes, path={row[acol].get('path')}")
                continue
            info = sf.info(io.BytesIO(audio_bytes))
            print(f"    {f} | 说话人={spk} | 采样率={info.samplerate} Hz | 时长={info.duration:.2f}s | 格式={info.format}")


if __name__ == "__main__":
    main()
