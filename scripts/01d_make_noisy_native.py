# -*- coding: utf-8 -*-
"""
阶段0 脚本 01d:给母语音频加"L2-ARCTIC 那种底噪", 构造噪声匹配对照组

背景(01b/01c 的发现):L2-ARCTIC 四位说话人的粗略 SNR 约 22~33 dB,
CMU ARCTIC 母语组约 42~60 dB。噪声和"母语/非母语"分组几乎完全绑定,
不处理的话, 口音组 Lq 偏高无法区分是"口音"还是"录音更吵"。

做法:
  1. 噪声频谱估计:对每位 L2 说话人, 在每条原始音频里取能量最低的 5% 帧
     (排除全 0 的数字静音帧), 平均它们的功率谱 -> 该说话人的"底噪形状"。
     语谱图显示 BWC 是宽带的雾, TNI 是 0.5 kHz 以下的低频嗡声, 所以按人分别估计。
  2. 生成噪声:白噪声 -> STFT -> 乘以底噪形状 -> 逆 STFT (平稳、频谱形状对得上的噪声)
  3. 按"同一个粗略 SNR 指标"(和 01b 完全一样的算法)二分搜索噪声音量,
     让加噪后的母语音频 SNR 精确落到目标值。

生成的条件(condition 列):
  original  原始音频(所有 8 位说话人)
  matched   母语 4 人 x 100 句。每条按句子配对:轮流指定一位 L2 说话人 k,
            用 k 的底噪形状, 目标 SNR = k 在同一句话上的 SNR
            -> 母语+噪声 组和 L2 组的噪声水平、噪声频谱分布都对齐
  snr40 / snr30 / snr25 / snr20
            母语 4 人 x 100 句, 用 4 位 L2 底噪形状的平均, 固定 SNR 档位
            -> 画"SNR 越低 Lq 越高"的剂量-反应曲线

输出:
  data/raw_noisy/<condition>/<utt_id>.wav   (16 kHz)
  metadata/metadata_all.csv                 original + 所有加噪行, 交给 01 统一预处理

用法:
    python scripts/01d_make_noisy_native.py
"""
import argparse
import os

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

SR = 16000
N_FFT, HOP = 512, 160
L2_SPEAKERS = ["BWC", "LXC", "ASI", "TNI"]
SWEEP_LEVELS = [40, 30, 25, 20]


# ---------------------------------------------------------------- 与 01b 相同的 SNR 指标
def frame_db(wav):
    rms = librosa.feature.rms(y=wav, frame_length=int(0.025 * SR), hop_length=int(0.010 * SR))[0]
    rms = rms[rms > 0]  # 排除全 0 的数字静音帧(01b 里它们造成了 185 dB 的离群值)
    return 20 * np.log10(rms + 1e-10)


def rough_snr(wav):
    db = frame_db(wav)
    return float(np.percentile(db, 95) - np.percentile(db, 5))


# ---------------------------------------------------------------- 底噪形状
def utterance_noise_psd(wav):
    P = np.abs(librosa.stft(wav, n_fft=N_FFT, hop_length=HOP)) ** 2  # [freq, frames]
    e = P.sum(axis=0)
    valid = e > 0
    P, e = P[:, valid], e[valid]
    quiet = e <= np.percentile(e, 5)
    psd = P[:, quiet].mean(axis=1)
    return psd / psd.sum()  # 只要形状, 归一化掉绝对音量


def shaped_noise(n, psd, rng):
    W = librosa.stft(rng.standard_normal(n), n_fft=N_FFT, hop_length=HOP)
    W *= np.sqrt(psd)[:, None]
    x = librosa.istft(W, hop_length=HOP, length=n)
    return x / (x.std() + 1e-12)


def mix_to_snr(clean, noise, target_db, n_iter=40):
    """二分搜索噪声幅度 g, 使 rough_snr(clean + g*noise) ≈ target_db (SNR 随 g 单调下降)"""
    lo, hi = -7.0, 1.0  # log10(g) 的搜索区间
    for _ in range(n_iter):
        mid = (lo + hi) / 2
        if rough_snr(clean + 10 ** mid * noise) > target_db:
            lo = mid  # SNR 还太高 -> 噪声加大
        else:
            hi = mid
    mix = clean + 10 ** ((lo + hi) / 2) * noise
    peak = np.abs(mix).max()
    if peak > 0.99:  # 整体缩放不改变 SNR
        mix = mix / peak * 0.99
    return mix.astype(np.float32), rough_snr(mix)


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="metadata/metadata.csv")
    ap.add_argument("--noise_csv", default="metadata/noise_floor.csv")
    ap.add_argument("--out_dir", default="data/raw_noisy")
    ap.add_argument("--out_csv", default="metadata/metadata_all.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    meta = pd.read_csv(args.metadata)
    snr_tab = pd.read_csv(args.noise_csv).set_index("utt_id")["snr_db"]

    # 1. 每位 L2 说话人的底噪形状
    profiles = {}
    for spk in L2_SPEAKERS:
        psds = []
        for p in meta.loc[meta["speaker"] == spk, "raw_audio_path"]:
            wav, _ = librosa.load(p, sr=SR, mono=True)
            psds.append(utterance_noise_psd(wav))
        profiles[spk] = np.mean(psds, axis=0)
    profiles["pooled"] = np.mean([profiles[s] for s in L2_SPEAKERS], axis=0)
    freqs = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    print("[底噪形状] 各频段能量占比(%)  <0.5k / 0.5-2k / 2-4k / 4-8k")
    for k, psd in profiles.items():
        bands = [psd[(freqs >= a) & (freqs < b)].sum() * 100 for a, b in [(0, 500), (500, 2000), (2000, 4000), (4000, 8001)]]
        print(f"    {k:6s}: " + " / ".join(f"{b:5.1f}" for b in bands))

    # 2. 匹配目标:每位 L2 说话人的 SNR 中位数(当某句是离群值时用来兜底)
    l2_median = {s: snr_tab[[u for u in snr_tab.index if u.startswith(s + "_")]].median() for s in L2_SPEAKERS}

    rows = [dict(r, condition="original", noise_profile="", target_snr_db=np.nan,
                 achieved_snr_db=snr_tab.get(r["utt_id"], np.nan))
            for r in meta.to_dict("records")]

    native = meta[meta["group"] == "native"].sort_values(["speaker", "sentence_id"])
    sent_index = {s: i for i, s in enumerate(sorted(meta["sentence_id"].unique()))}
    spk_index = {s: i for i, s in enumerate(sorted(native["speaker"].unique()))}
    rng = np.random.default_rng(args.seed)

    jobs = []
    for r in native.to_dict("records"):
        k = L2_SPEAKERS[(spk_index[r["speaker"]] + sent_index[r["sentence_id"]]) % len(L2_SPEAKERS)]
        tgt = snr_tab.get(f"{k}_{r['sentence_id']}", np.nan)
        if not np.isfinite(tgt) or tgt > 60:  # 离群(如 TNI_arctic_a0286)-> 用该说话人中位数
            tgt = l2_median[k]
        jobs.append((r, "matched", k, float(tgt)))
        for lv in SWEEP_LEVELS:
            jobs.append((r, f"snr{lv}", "pooled", float(lv)))

    print(f"\n[生成] 共 {len(jobs)} 条加噪音频")
    for i, (r, cond, prof, tgt) in enumerate(jobs):
        clean, _ = librosa.load(r["raw_audio_path"], sr=SR, mono=True)
        noise = shaped_noise(len(clean), profiles[prof], rng)
        mix, achieved = mix_to_snr(clean, noise, tgt)

        utt_id = f"{r['utt_id']}_{cond}"
        d = os.path.join(args.out_dir, cond)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"{utt_id}.wav").replace("\\", "/")
        sf.write(path, mix, SR)

        rows.append(dict(r, utt_id=utt_id, raw_audio_path=path, condition=cond,
                         noise_profile=prof, target_snr_db=round(tgt, 2), achieved_snr_db=round(achieved, 2)))
        if (i + 1) % 200 == 0:
            print(f"  已生成 {i + 1}/{len(jobs)}")

    out = pd.DataFrame(rows)
    out.to_csv(args.out_csv, index=False, encoding="utf-8")
    print(f"\n[完成] {len(out)} 条写入 {args.out_csv}")

    # 3. 自检:加噪后的母语组 SNR 是否落到了 L2 组的范围
    chk = out.copy()
    chk["cell"] = np.where(chk["condition"] == "original", chk["group"] + "-original", "native-" + chk["condition"])
    print("\n[自检] 各条件的粗略 SNR (dB):  中位数 / 10% 分位 / 90% 分位 / 与目标的最大偏差")
    for cell, g in chk.groupby("cell"):
        dev = (g["achieved_snr_db"] - g["target_snr_db"]).abs().max()
        dev_s = f"{dev:.2f}" if np.isfinite(dev) else "  - "
        print(f"    {cell:22s}  {g['achieved_snr_db'].median():6.1f} / {g['achieved_snr_db'].quantile(.1):6.1f}"
              f" / {g['achieved_snr_db'].quantile(.9):6.1f}   {dev_s}")


if __name__ == "__main__":
    main()