# -*- coding: utf-8 -*-
"""
阶段3 脚本 08:在 100 句测试句上评估 Adapter —— 能否缩小 L2 的 ΔWER 差距?

对每个 Adapter(native/mandarin x k=1/2)和每条测试音频:
    q_k(来自 02 保存的码本) + Adapter(q_k) -> SpeechTokenizer 解码器 -> 16 kHz 音频 -> whisper-small
    ΔWER = WER(修复后的重建) − WER(原始音频), 每条错误词数截断到参考词数(与 05 相同)
"不加 Adapter"的结果直接取自阶段二(results/asr_per_item.csv), 原始音频的转写也复用阶段二的。

测试组:
    native_clean    母语四人原始
    native_matched  母语四人 + 匹配噪声         <- 口音对比的基准
    Mandarin        BWC, LXC   (mandarin Adapter 训练时见过这两个人, 但没见过这些句子)
    Hindi           ASI, TNI   (两个 Adapter 都没见过的口音)
口音差距 gap = ΔWER(L2 组) − ΔWER(native_matched), 对句子 bootstrap 95% CI。

输出:
    data/adapter_recon/<adapter>/<utt_id>.wav
    results/adapter_asr_raw.csv          (边跑边写, 中断后可续跑)
    results/adapter_eval.csv             每个 条件 x k x 测试组 的 ΔWER 与 CI
    results/figures/adapter_delta_wer.png

用法:
    python scripts/08_eval_adapter.py
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch

from adapter_lib import WhisperTranscriber, codes_to_tensor, import_script, load_adapter, load_speechtokenizer

GROUPS = ["native_clean", "native_matched", "Mandarin", "Hindi"]
COND_ORDER = ["none", "native", "mandarin"]
COND_COLOR = {"none": "#9c9c9c", "native": "#257de0", "mandarin": "#00b894"}
COND_LABEL = {"none": "No adapter", "native": "Adapter trained on native (+noise)",
              "mandarin": "Adapter trained on Mandarin L2"}
TEXT, GRID = "#333333", "#e6e6e6"
N_BOOT = 2000


def group_of(r):
    if r["cell"] == "l2":
        return r["l1"]
    return r["cell"]


@torch.no_grad()
def reconstruct(st, adapter, k, codes_np, n_samples, device, m04):
    c = codes_to_tensor(codes_np, device)
    qk = st.quantizer.decode(c[:k])
    wav = st.decoder(qk + adapter(qk))[0, 0].float().cpu().numpy()
    wav = m04.fit_length(wav, n_samples)
    peak = np.abs(wav).max()
    return wav / peak * 0.999 if peak > 0.999 else wav


def boot_delta(rec, orig, rng, sents):
    def sums(d):
        g = d.groupby("sentence_id")[["n_err_clip", "n_ref"]].sum().reindex(sents).fillna(0)
        return g["n_err_clip"].values, g["n_ref"].values
    er, nr = sums(rec)
    eo, no = sums(orig)
    idx = rng.integers(0, len(sents), size=(N_BOOT, len(sents)))
    point = er.sum() / nr.sum() - eo.sum() / no.sum()
    boot = er[idx].sum(1) / nr[idx].sum(1) - eo[idx].sum(1) / no[idx].sum(1)
    return point, boot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="metadata/metadata_all_processed.csv")
    ap.add_argument("--asr_items", default="results/asr_per_item.csv")
    ap.add_argument("--codes_dir", default="results/codes/speechtokenizer")
    ap.add_argument("--adapter_dir", default="checkpoints/adapters")
    ap.add_argument("--ckpt_dir", default="checkpoints/speechtokenizer")
    ap.add_argument("--recon_dir", default="data/adapter_recon")
    ap.add_argument("--asr_raw", default="results/adapter_asr_raw.csv")
    ap.add_argument("--out_csv", default="results/adapter_eval.csv")
    ap.add_argument("--whisper", default="openai/whisper-small")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    m04 = import_script("04_reconstruct_and_asr.py")
    pd.set_option("display.width", 200)

    meta = m04.select_rows(args.metadata, 0)
    meta["group"] = meta.apply(group_of, axis=1)
    adapters = sorted(glob.glob(os.path.join(args.adapter_dir, "*_k*.pt")))
    print(f"[开始] {len(meta)} 条测试音频, Adapter: {[os.path.basename(a) for a in adapters]}")

    # --- 1. 重建 ---
    st = load_speechtokenizer(args.ckpt_dir, device)
    todo_asr = []
    for ap_path in adapters:
        adapter, ck = load_adapter(ap_path, device)
        name = os.path.basename(ap_path)[:-3]
        out_dir = os.path.join(args.recon_dir, name)
        os.makedirs(out_dir, exist_ok=True)
        n_new = 0
        for r in meta.to_dict("records"):
            out = os.path.join(out_dir, f"{r['utt_id']}.wav").replace("\\", "/")
            if not os.path.exists(out):
                n_ref = sf.info(r["proc_16k_path"]).frames
                wav = reconstruct(st, adapter, ck["k"], np.load(os.path.join(args.codes_dir, f"{r['utt_id']}.npy")),
                                  n_ref, device, m04)
                sf.write(out, wav, 16000)
                n_new += 1
            todo_asr.append({"utt_id": r["utt_id"], "cond": ck["train_set"], "k": ck["k"], "path": out})
        print(f"  [重建] {name}: 新生成 {n_new} 条")
    del st
    if device == "cuda":
        torch.cuda.empty_cache()

    # --- 2. 转写(可续跑) ---
    todo = pd.DataFrame(todo_asr)
    if os.path.exists(args.asr_raw):
        done = pd.read_csv(args.asr_raw)
        keys = set(zip(done["utt_id"], done["cond"], done["k"]))
        todo = todo[[(u, c, k) not in keys for u, c, k in zip(todo["utt_id"], todo["cond"], todo["k"])]]
    print(f"[转写] 本次要转写 {len(todo)} 条")
    if len(todo):
        asr = WhisperTranscriber(args.whisper, device)
        header = not os.path.exists(args.asr_raw)
        chunk = 400
        for b in range(0, len(todo), chunk):
            part = todo.iloc[b:b + chunk].copy()
            part["hyp"] = asr([sf.read(p, dtype="float32")[0] for p in part["path"]])
            part[["utt_id", "cond", "k", "hyp"]].to_csv(args.asr_raw, mode="a", header=header, index=False,
                                                        encoding="utf-8")
            header = False
            print(f"    {min(b + chunk, len(todo))}/{len(todo)}")

    # --- 3. ΔWER ---
    norm = m04.make_normalizer(args.whisper)
    new = pd.read_csv(args.asr_raw).drop_duplicates(["utt_id", "cond", "k"], keep="last")
    new = new.merge(meta[["utt_id", "speaker", "sentence_id", "group", "text"]], on="utt_id")
    new["hyp"] = new["hyp"].fillna("")
    new["n_err"], new["n_ref"] = zip(*[m04.word_errors(norm(t), norm(h)) for t, h in zip(new["text"], new["hyp"])])

    old = pd.read_csv(args.asr_items)
    old = old.drop(columns=[c for c in ["group"] if c in old.columns]).merge(meta[["utt_id", "group"]], on="utt_id")
    orig = old[old["tokenizer"] == "orig"].copy()
    none = old[(old["tokenizer"] == "speechtokenizer") & (old["k"].isin(new["k"].unique()))].copy()
    none["cond"] = "none"
    allrec = pd.concat([none[["utt_id", "speaker", "sentence_id", "group", "cond", "k", "n_err", "n_ref", "hyp"]],
                        new[["utt_id", "speaker", "sentence_id", "group", "cond", "k", "n_err", "n_ref", "hyp"]]])
    for d in (allrec, orig):
        d["n_err_clip"] = np.minimum(d["n_err"], d["n_ref"])
    sents = sorted(meta["sentence_id"].unique())
    halluc = (allrec["hyp"].fillna("").astype(str).str.split().str.len() > 2 * allrec["n_ref"]).sum()
    print(f"[幻觉] 输出词数 > 2 x 参考词数: {halluc} 条")

    rows, boots = [], {}
    for (cond, k, grp), g in allrec.groupby(["cond", "k", "group"]):
        p, b = boot_delta(g, orig[orig["group"] == grp], rng, sents)
        boots[(cond, k, grp)] = b
        rows.append({"cond": cond, "k": k, "group": grp, "delta_wer": p * 100,
                     "ci_low": np.percentile(b, 2.5) * 100, "ci_high": np.percentile(b, 97.5) * 100})
    res = pd.DataFrame(rows)
    gaps = []
    for (cond, k), _ in res.groupby(["cond", "k"]):
        for grp in ["Mandarin", "Hindi"]:
            gb = boots[(cond, k, grp)] - boots[(cond, k, "native_matched")]
            gaps.append({"cond": cond, "k": k, "group": grp, "gap": gb.mean() * 100,
                         "gap_point": (res.query("cond==@cond and k==@k and group==@grp")["delta_wer"].iloc[0]
                                       - res.query("cond==@cond and k==@k and group=='native_matched'")["delta_wer"].iloc[0]),
                         "gap_ci_low": np.percentile(gb, 2.5) * 100, "gap_ci_high": np.percentile(gb, 97.5) * 100})
    gap = pd.DataFrame(gaps)
    res.merge(gap.drop(columns="gap"), on=["cond", "k", "group"], how="left").to_csv(args.out_csv, index=False)

    for k in sorted(res["k"].unique()):
        s = res[res["k"] == k]
        print(f"\n===== k={k}: ΔWER(百分点, 截断后), 行=条件, 列=测试组 =====")
        print(s.pivot(index="cond", columns="group", values="delta_wer").reindex(COND_ORDER)[GROUPS].round(2).to_string())
        print(f"----- k={k}: 口音差距 = ΔWER(L2组) − ΔWER(native_matched), [95% CI] -----")
        gk = gap[gap["k"] == k]
        for cond in COND_ORDER:
            line = "  ".join(f"{grp}: {r.gap_point:5.2f} [{r.gap_ci_low:5.2f}, {r.gap_ci_high:5.2f}]"
                             for grp in ["Mandarin", "Hindi"]
                             for r in gk[(gk["cond"] == cond) & (gk["group"] == grp)].itertuples())
            print(f"  {cond:9s} {line}")

    print("\n[说话人 ΔWER, 百分点]")
    for (cond, k), g in allrec.groupby(["cond", "k"]):
        sp = {}
        for spk, gs in g.groupby("speaker"):
            o = orig[orig["utt_id"].isin(gs["utt_id"])]
            sp[spk] = round(float((gs["n_err_clip"].sum() / gs["n_ref"].sum() - o["n_err_clip"].sum() / o["n_ref"].sum()) * 100), 1)
        print(f"  {cond:9s} k={k}: {sp}")

    # --- 4. 图 ---
    ks = sorted(res["k"].unique())
    fig, axes = plt.subplots(1, len(ks), figsize=(6.0 * len(ks), 4.0), sharey=True)
    axes = np.atleast_1d(axes)
    w = 0.26
    for ax, k in zip(axes, ks):
        for j, cond in enumerate(COND_ORDER):
            s = res[(res["k"] == k) & (res["cond"] == cond)].set_index("group").reindex(GROUPS)
            x = np.arange(len(GROUPS)) + (j - 1) * w
            ax.bar(x, s["delta_wer"], width=w - 0.03, color=COND_COLOR[cond], label=COND_LABEL[cond])
            ax.errorbar(x, s["delta_wer"], yerr=[s["delta_wer"] - s["ci_low"], s["ci_high"] - s["delta_wer"]],
                        fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
        ax.set_xticks(np.arange(len(GROUPS)))
        ax.set_xticklabels(["Native\n(clean)", "Native\n+ matched noise", "Mandarin L2", "Hindi L2\n(unseen accent)"],
                           fontsize=8)
        ax.set_title(f"SpeechTokenizer, first {k} layer(s) ({0.5 * k:g} kbps)", loc="left", color=TEXT, fontsize=10)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT, labelsize=8)
    axes[0].set_ylabel("ΔWER (points), 95% CI", color=TEXT, fontsize=9)
    axes[-1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fp = os.path.join("results", "figures", "adapter_delta_wer.png")
    fig.savefig(fp, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[图] {fp}\n[完成] {args.out_csv}")


if __name__ == "__main__":
    main()
