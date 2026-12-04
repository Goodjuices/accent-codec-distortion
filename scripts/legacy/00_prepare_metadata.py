# -*- coding: utf-8 -*-
"""
阶段0 脚本1/2:构建统一的 metadata.csv

功能:
1. 解析 CMU ARCTIC 的 txt.done.data (Festival格式) 和 L2-ARCTIC 的 PROMPTS 文件
2. 找出母语组(bdl, slt)和非母语组(BWC, LXC, ASI, TNI)六位说话人
   "都有录音、且文本完全一致"的句子ID交集
3. 从交集中抽取30句,生成 metadata.csv

用法:
    python 00_prepare_metadata.py \
        --cmu_root /path/to/cmu_arctic \
        --l2_root /path/to/l2_arctic \
        --out metadata.csv --n_sentences 30

目录结构假设(如果你下载后目录结构不同,请先运行本脚本内的 debug 部分看打印结果,
再按提示调整下面的 PATH 拼接逻辑 —— 不同年份/来源的压缩包目录名可能略有差异):
    cmu_root/
        cmu_us_bdl_arctic/etc/txt.done.data
        cmu_us_bdl_arctic/wav/arctic_a0001.wav ...
        cmu_us_slt_arctic/etc/txt.done.data
        cmu_us_slt_arctic/wav/...
    l2_root/
        PROMPTS                      <- 根目录共享的文本文件
        BWC/wav/arctic_a0001.wav ...
        LXC/wav/...
        ASI/wav/...
        TNI/wav/...
"""
import argparse
import os
import re
import random
import pandas as pd

NATIVE_SPEAKERS = {"bdl": "M", "slt": "F"}
NONNATIVE_SPEAKERS = {
    "BWC": ("Mandarin", "M"),
    "LXC": ("Mandarin", "F"),
    "ASI": ("Hindi", "M"),
    "TNI": ("Hindi", "F"),
}


def parse_festival_format(path):
    """解析形如: ( arctic_a0001 "Author of the danger trail..." ) 的行"""
    pattern = re.compile(r'\(\s*(\S+)\s+"(.+)"\s*\)')
    out = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                out[m.group(1)] = m.group(2).strip()
    return out


def parse_simple_format(path):
    """兜底解析: 形如 arctic_a0001 Author of the danger trail... (无括号无引号)"""
    out = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) == 2 and parts[0].startswith("arctic"):
                out[parts[0]] = parts[1].strip().strip('"')
    return out


def load_prompts(path):
    prompts = parse_festival_format(path)
    if len(prompts) < 100:  # 说明格式不对,尝试兜底解析
        prompts = parse_simple_format(path)
    print(f"[解析] {path} -> 共解析出 {len(prompts)} 句 (请人工抽查前3条是否正确)")
    for i, (k, v) in enumerate(prompts.items()):
        if i >= 3:
            break
        print(f"    {k}: {v}")
    return prompts


def normalize_text(t):
    """归一化文本用于跨语料比较是否为"同一句话":小写、去标点、去多余空格"""
    t = t.lower()
    t = re.sub(r"[^a-z0-9\s]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmu_root", required=True)
    ap.add_argument("--l2_root", required=True)
    ap.add_argument("--out", default="metadata.csv")
    ap.add_argument("--n_sentences", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)

    # --- 1. 解析文本 ---
    speaker_prompts = {}
    speaker_wavdir = {}

    for spk in NATIVE_SPEAKERS:
        prompt_path = os.path.join(args.cmu_root, f"cmu_us_{spk}_arctic", "etc", "txt.done.data")
        wav_dir = os.path.join(args.cmu_root, f"cmu_us_{spk}_arctic", "wav")
        speaker_prompts[spk] = load_prompts(prompt_path)
        speaker_wavdir[spk] = wav_dir

    l2_prompt_path = os.path.join(args.l2_root, "PROMPTS")
    l2_prompts_shared = load_prompts(l2_prompt_path)
    for spk in NONNATIVE_SPEAKERS:
        speaker_prompts[spk] = l2_prompts_shared  # L2-ARCTIC 六位共用同一份 PROMPTS
        speaker_wavdir[spk] = os.path.join(args.l2_root, spk, "wav")

    # --- 2. 找出6位说话人都有录音、且文本完全一致(归一化后)的句子ID ---
    all_speakers = list(NATIVE_SPEAKERS.keys()) + list(NONNATIVE_SPEAKERS.keys())

    common_ids = None
    for spk in all_speakers:
        wav_ids = set()
        if os.path.isdir(speaker_wavdir[spk]):
            for fn in os.listdir(speaker_wavdir[spk]):
                if fn.endswith(".wav"):
                    wav_ids.add(fn[:-4])
        available = wav_ids & set(speaker_prompts[spk].keys())
        common_ids = available if common_ids is None else (common_ids & available)

    print(f"[交集] 6位说话人都有录音的句子ID数量: {len(common_ids)}")

    # 用第一位说话人(bdl)的文本作为参照,过滤掉文本对不上的ID(理论上应该都对得上,
    # 这一步是双重保险,防止不同speaker目录下文本有细微差异)
    ref_texts = {sid: normalize_text(speaker_prompts["bdl"][sid]) for sid in common_ids}
    final_ids = []
    for sid in common_ids:
        texts = {normalize_text(speaker_prompts[spk][sid]) for spk in all_speakers}
        if len(texts) == 1:  # 六位说话人这句话的文本完全一致
            final_ids.append(sid)

    print(f"[文本一致性校验后] 剩余可用句子数量: {len(final_ids)}")
    if len(final_ids) < args.n_sentences:
        raise RuntimeError(
            f"可用句子只有 {len(final_ids)} 句,少于要求的 {args.n_sentences} 句,"
            f"请检查PROMPTS解析是否正确,或降低 --n_sentences"
        )

    random.shuffle(final_ids)
    selected_ids = sorted(final_ids[: args.n_sentences])

    # --- 3. 生成 metadata.csv ---
    rows = []
    for spk in NATIVE_SPEAKERS:
        for sid in selected_ids:
            rows.append({
                "utt_id": f"{spk}_{sid}",
                "speaker": spk,
                "group": "native",
                "l1": "English",
                "gender": NATIVE_SPEAKERS[spk],
                "sentence_id": sid,
                "text": speaker_prompts[spk][sid],
                "raw_audio_path": os.path.join(speaker_wavdir[spk], f"{sid}.wav"),
            })
    for spk, (l1, gender) in NONNATIVE_SPEAKERS.items():
        for sid in selected_ids:
            rows.append({
                "utt_id": f"{spk}_{sid}",
                "speaker": spk,
                "group": "nonnative",
                "l1": l1,
                "gender": gender,
                "sentence_id": sid,
                "text": speaker_prompts[spk][sid],
                "raw_audio_path": os.path.join(speaker_wavdir[spk], f"{sid}.wav"),
            })

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"[完成] 共 {len(df)} 条记录 (6位说话人 x {args.n_sentences}句) 写入 {args.out}")
    print(df.groupby(["group", "l1", "speaker"]).size())


if __name__ == "__main__":
    main()
