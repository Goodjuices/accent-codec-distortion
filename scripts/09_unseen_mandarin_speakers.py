# -*- coding: utf-8 -*-
"""
阶段3 脚本 09:用两位"没见过的中文背景说话人"测试 Adapter —— 学到的是口音, 还是说话人?

为什么需要:08 里 mandarin Adapter 把中文组的 ΔWER 降了约 1/3, 但它训练时见过 BWC 和 LXC
(虽然是不同的句子)。这个提升可能只是"适应了这两个人的声音", 不一定是"适应了中文口音"。
L2-ARCTIC 里还有另外两位中文背景说话人 NCC(女)、TXHC(男), 镜像里都有。
用他们的同样 100 句测试句再测一遍:
    如果 mandarin Adapter 在 NCC/TXHC 上也明显有效 -> 学到的是口音
    如果只对 BWC/LXC 有效                        -> 主要是说话人适应
印地语组(ASI, TNI)仍是"口音也没见过"的对照。

流程与测试集完全一致:下载 -> 01 的 process_one -> SpeechTokenizer 编码 ->
    原始 / 只用前 k 层(不加 Adapter) / 加 native Adapter / 加 mandarin Adapter -> whisper-small -> 截断 WER

输出:
    data/unseen/{raw,proc,codes,recon}/
    results/unseen_mandarin_items.csv
    results/adapter_generalization.csv
    results/figures/adapter_generalization.png

用法:
    python scripts/09_unseen_mandarin_speakers.py
"""
import argparse
import io
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import HfApi, HfFileSystem

from adapter_lib import (WhisperTranscriber, codes_to_tensor, import_script, load_adapter,
                         load_speechtokenizer)

REPO = "changelinglab/cmul2arctic-l1cls"
META_COLS = ["corpus", "l1_label", "speaker_id", "utt_id"]
NEW_SPEAKERS = {"NCC": "F", "TXHC": "M"}
SR = 16000
N_BOOT = 2000
GROUPS = ["native_matched", "Mandarin (seen speakers)", "Mandarin (unseen speakers)", "Hindi (unseen accent)"]
COND_ORDER = ["none", "native", "mandarin"]
COND_COLOR = {"none": "#9c9c9c", "native": "#257de0", "mandarin": "#00b894"}
COND_LABEL = {"none": "No adapter", "native": "Adapter trained on native (+noise)",
              "mandarin": "Adapter trained on Mandarin L2 (BWC, LXC)"}
TEXT, GRID = "#333333", "#e6e6e6"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_meta", default="metadata/metadata.csv")
    ap.add_argument("--root", default="data/unseen")
    ap.add_argument("--ckpt_dir", default="checkpoints/speechtokenizer")
    ap.add_argument("--adapter_dir", default="checkpoints/adapters")
    ap.add_argument("--adapter_items", default="results/adapter_asr_raw.csv")
    ap.add_argument("--stage2_items", default="results/asr_per_item.csv")
    ap.add_argument("--metadata", default="metadata/metadata_all_processed.csv")
    ap.add_argument("--whisper", default="openai/whisper-small")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    m01 = import_script("01_preprocess_audio.py")
    m04 = import_script("04_reconstruct_and_asr.py")
    m08 = import_script("08_eval_adapter.py")
    for sub in ["raw", "proc", "codes", "recon"]:
        os.makedirs(os.path.join(args.root, sub), exist_ok=True)
    pd.set_option("display.width", 200)

    test_meta = pd.read_csv(args.test_meta)
    test_sids = sorted(test_meta["sentence_id"].unique())
    text_of = test_meta.drop_duplicates("sentence_id").set_index("sentence_id")["text"]

    # --- 1. 下载 NCC / TXHC 的 100 句测试句 ---
    api, fs = HfApi(), HfFileSystem()
    files = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet"))

    def open_pf(path):
        return pq.ParquetFile(fs.open(f"datasets/{REPO}/{path}", "rb"))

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
    need = meta[meta["speaker_id"].isin(NEW_SPEAKERS) & meta["sentence_id"].isin(test_sids)]
    need = need.drop_duplicates(["speaker_id", "sentence_id"])
    for spk in NEW_SPEAKERS:
        got = need[need["speaker_id"] == spk]
        print(f"[数据] {spk}: l1_label={set(got['l1_label'])}, 测试句 {len(got)}/{len(test_sids)}")

    rows = []
    for (f, rg), sub in need.groupby(["_file", "_rg"]):
        audio = open_pf(f).read_row_group(rg, columns=["audio"]).column("audio").to_pylist()
        for r in sub.to_dict("records"):
            utt = f"{r['speaker_id']}_{r['sentence_id']}"
            raw = os.path.join(args.root, "raw", f"{utt}.wav")
            wav, sr = sf.read(io.BytesIO(audio[r["_row"]]["bytes"]), dtype="float32")
            assert sr == SR
            sf.write(raw, wav, SR)
            proc, _ = m01.process_one(raw, -23.0, 30.0, 7000.0)
            pp = os.path.join(args.root, "proc", f"{utt}.wav").replace("\\", "/")
            sf.write(pp, proc, SR)
            rows.append({"utt_id": utt, "speaker": r["speaker_id"], "sentence_id": r["sentence_id"],
                         "group": "Mandarin (unseen speakers)", "proc_16k_path": pp,
                         "text": text_of[r["sentence_id"]]})
    items = pd.DataFrame(rows)
    print(f"[数据] 下载并预处理 {len(items)} 条")

    # --- 2. 编码 + 各条件重建 ---
    st = load_speechtokenizer(args.ckpt_dir, device)
    adapters = {}
    for name in ["native_k1", "native_k2", "mandarin_k1", "mandarin_k2"]:
        adapters[name] = load_adapter(os.path.join(args.adapter_dir, f"{name}.pt"), device)[0]
    jobs = []
    with torch.no_grad():
        for r in items.to_dict("records"):
            wav, _ = sf.read(r["proc_16k_path"], dtype="float32")
            codes = st.encode(torch.from_numpy(wav)[None, None].to(device))[:, 0].cpu().numpy().astype(np.int16)
            np.save(os.path.join(args.root, "codes", f"{r['utt_id']}.npy"), codes)
            jobs.append((r["utt_id"], "orig", 0, wav))
            c = codes_to_tensor(codes, device)
            for k in (1, 2):
                w = m04.fit_length(st.decode(c[:k])[0, 0].float().cpu().numpy(), len(wav))
                jobs.append((r["utt_id"], "none", k, w))
                for cond in ("native", "mandarin"):
                    w = m08.reconstruct(st, adapters[f"{cond}_k{k}"], k, codes, len(wav), device, m04)
                    jobs.append((r["utt_id"], cond, k, w))
    del st, adapters
    if device == "cuda":
        torch.cuda.empty_cache()

    # --- 3. 转写 + 截断 WER ---
    print(f"[转写] {len(jobs)} 条")
    asr = WhisperTranscriber(args.whisper, device)
    hyps = asr([j[3] for j in jobs])
    norm = m04.make_normalizer(args.whisper)
    res = pd.DataFrame([{"utt_id": u, "cond": c, "k": k, "hyp": h} for (u, c, k, _), h in zip(jobs, hyps)])
    res = res.merge(items[["utt_id", "speaker", "sentence_id", "group", "text"]], on="utt_id")
    res["n_err"], res["n_ref"] = zip(*[m04.word_errors(norm(t), norm(h)) for t, h in zip(res["text"], res["hyp"])])
    res["n_err_clip"] = np.minimum(res["n_err"], res["n_ref"])
    res.to_csv("results/unseen_mandarin_items.csv", index=False, encoding="utf-8")
    halluc = (res["hyp"].fillna("").str.split().str.len() > 2 * res["n_ref"]).sum()
    print(f"[幻觉] {halluc} 条")

    # --- 4. 与 08 的已有结果合并:见过的中文说话人、印地语、母语加噪 ---
    meta_all = m04.select_rows(args.metadata, 0)
    meta_all["g"] = np.where(meta_all["cell"] == "native_matched", "native_matched",
                    np.where(meta_all["l1"] == "Mandarin", "Mandarin (seen speakers)",
                    np.where(meta_all["l1"] == "Hindi", "Hindi (unseen accent)", "other")))
    old = pd.read_csv(args.stage2_items)
    orig_old = old[old["tokenizer"] == "orig"][["utt_id", "n_err", "n_ref"]].assign(cond="orig", k=0)
    none_old = old[(old["tokenizer"] == "speechtokenizer") & old["k"].isin([1, 2])][["utt_id", "k", "n_err", "n_ref"]].assign(cond="none")
    ad = pd.read_csv(args.adapter_items).drop_duplicates(["utt_id", "cond", "k"], keep="last")
    ad = ad.merge(meta_all[["utt_id", "text"]], on="utt_id")
    ad["hyp"] = ad["hyp"].fillna("")
    ad["n_err"], ad["n_ref"] = zip(*[m04.word_errors(norm(t), norm(h)) for t, h in zip(ad["text"], ad["hyp"])])
    prev = pd.concat([orig_old, none_old, ad[["utt_id", "cond", "k", "n_err", "n_ref"]]])
    prev = prev.merge(meta_all[["utt_id", "speaker", "sentence_id", "g"]].rename(columns={"g": "group"}), on="utt_id")
    prev = prev[prev["group"] != "other"]
    prev["n_err_clip"] = np.minimum(prev["n_err"], prev["n_ref"])
    allr = pd.concat([prev, res[["utt_id", "cond", "k", "n_err", "n_ref", "n_err_clip", "speaker", "sentence_id", "group"]]])

    out, boots = [], {}
    for grp in GROUPS:
        o = allr[(allr["group"] == grp) & (allr["cond"] == "orig")]
        for cond in COND_ORDER:
            for k in (1, 2):
                rec = allr[(allr["group"] == grp) & (allr["cond"] == cond) & (allr["k"] == k)]
                if rec.empty:
                    continue
                p, b = m08.boot_delta(rec, o, rng, test_sids)
                boots[(grp, cond, k)] = b
                out.append({"group": grp, "cond": cond, "k": k, "delta_wer": p * 100,
                            "ci_low": np.percentile(b, 2.5) * 100, "ci_high": np.percentile(b, 97.5) * 100})
    out = pd.DataFrame(out)
    # 每个组相对"不加 Adapter"的改善, 带 CI
    imp = []
    for (grp, cond, k), b in boots.items():
        if cond == "none":
            continue
        d = (boots[(grp, "none", k)] - b) * 100
        imp.append({"group": grp, "cond": cond, "k": k, "improvement": float(np.mean(d)),
                    "imp_ci_low": np.percentile(d, 2.5), "imp_ci_high": np.percentile(d, 97.5)})
    imp = pd.DataFrame(imp)
    out.merge(imp, on=["group", "cond", "k"], how="left").to_csv("results/adapter_generalization.csv", index=False)

    for k in (1, 2):
        print(f"\n===== k={k}: ΔWER(百分点, 截断后) =====")
        print(out[out["k"] == k].pivot(index="cond", columns="group", values="delta_wer")
              .reindex(COND_ORDER)[GROUPS].round(2).to_string())
        print(f"----- k={k}: 相对'不加 Adapter'降低了多少 ΔWER(百分点, 正数 = 变好), [95% CI] -----")
        ik = imp[imp["k"] == k]
        for cond in ["native", "mandarin"]:
            parts_ = [f"{r.group}: {r.improvement:5.2f} [{r.imp_ci_low:5.2f}, {r.imp_ci_high:5.2f}]"
                      for r in ik[ik["cond"] == cond].set_index("group").reindex(GROUPS).reset_index().itertuples()
                      if pd.notna(r.improvement)]
            print(f"  {cond:9s} " + " | ".join(parts_))

    print("\n[说话人 ΔWER, 百分点]")
    for k in (1, 2):
        for cond in COND_ORDER:
            sp = {}
            for spk, g in allr[(allr["cond"] == cond) & (allr["k"] == k)].groupby("speaker"):
                o = allr[(allr["cond"] == "orig") & allr["utt_id"].isin(g["utt_id"])]
                sp[spk] = round(float((g["n_err_clip"].sum() / g["n_ref"].sum()
                                       - o["n_err_clip"].sum() / o["n_ref"].sum()) * 100), 1)
            print(f"  k={k} {cond:9s} {sp}")

    # --- 5. 图 ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0), sharey=True)
    w = 0.26
    for ax, k in zip(axes, (1, 2)):
        for j, cond in enumerate(COND_ORDER):
            s = out[(out["k"] == k) & (out["cond"] == cond)].set_index("group").reindex(GROUPS)
            x = np.arange(len(GROUPS)) + (j - 1) * w
            ax.bar(x, s["delta_wer"], width=w - 0.03, color=COND_COLOR[cond], label=COND_LABEL[cond])
            ax.errorbar(x, s["delta_wer"], yerr=[s["delta_wer"] - s["ci_low"], s["ci_high"] - s["delta_wer"]],
                        fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
        ax.set_xticks(np.arange(len(GROUPS)))
        ax.set_xticklabels(["Native\n+ matched noise", "Mandarin\n(BWC, LXC: seen)",
                            "Mandarin\n(NCC, TXHC: unseen)", "Hindi\n(unseen accent)"], fontsize=8)
        ax.set_title(f"SpeechTokenizer, first {k} layer(s) ({0.5 * k:g} kbps)", loc="left", color=TEXT, fontsize=10)
        for sp_ in ["top", "right"]:
            ax.spines[sp_].set_visible(False)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT, labelsize=8)
    axes[0].set_ylabel("ΔWER (points), 95% CI", color=TEXT, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fp = "results/figures/adapter_generalization.png"
    fig.savefig(fp, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[图] {fp}\n[完成] results/adapter_generalization.csv")


if __name__ == "__main__":
    main()