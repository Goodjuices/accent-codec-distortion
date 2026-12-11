# -*- coding: utf-8 -*-
"""
阶段3 脚本 07:训练残差补偿 Adapter(自监督, 不用任何文本标签)

任务:输入只用前 k 层码本的量化特征 q_k, 预测缺失的残差 r = q_8 - q_k。
损失:归一化 MSE = MSE(r_hat, r) / Var(r)
      = 1 表示"等于什么都不做"(Adapter 输出 0), 越小越好;1 - 它 = 补回了多少比例的残差能量。
同时报告特征层面的相对误差 ||q_8 - (q_k + r_hat)||^2 / ||q_8||^2, 并和不加 Adapter 时比较。

默认一次训练 4 个 Adapter:训练集 {native, mandarin} x k {1, 2}, 每个几分钟。
只在验证集(60 句, 与测试句不重叠)上挑最好的一步保存。

输出:
  checkpoints/adapters/<train_set>_k<k>.pt
  results/adapter_training_log.csv

用法:
    python scripts/07_train_adapter.py                       # 4 个全训
    python scripts/07_train_adapter.py --sets native --ks 1  # 只训一个
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from adapter_lib import ResidualAdapter, codes_to_tensor, load_speechtokenizer, n_params


@torch.no_grad()
def build_features(st, df, k, device):
    """对每条音频算 q_k 和残差 r = q_8 - q_k, 以 fp16 存在 CPU 上"""
    feats = []
    for p in df["codes_path"]:
        c = codes_to_tensor(np.load(p), device)
        qk = st.quantizer.decode(c[:k])
        q8 = st.quantizer.decode(c)
        feats.append((qk[0].half().cpu(), (q8 - qk)[0].half().cpu()))
    return feats


def sample_batch(feats, batch_size, seg_len, rng, device):
    xs, ys, ms = [], [], []
    for i in rng.integers(0, len(feats), batch_size):
        qk, r = feats[i]
        T = qk.shape[-1]
        if T > seg_len:
            s = int(rng.integers(0, T - seg_len + 1))
            qk, r, m = qk[:, s:s + seg_len], r[:, s:s + seg_len], torch.ones(seg_len)
        else:
            pad = seg_len - T
            qk = torch.nn.functional.pad(qk, (0, pad))
            r = torch.nn.functional.pad(r, (0, pad))
            m = torch.cat([torch.ones(T), torch.zeros(pad)])
        xs.append(qk)
        ys.append(r)
        ms.append(m)
    return (torch.stack(xs).float().to(device), torch.stack(ys).float().to(device),
            torch.stack(ms)[:, None, :].to(device))


@torch.no_grad()
def evaluate(model, feats, r_var, device):
    se = n = 0.0
    err_after = err_before = q8_energy = 0.0
    for qk, r in feats:
        qk, r = qk[None].float().to(device), r[None].float().to(device)
        rh = model(qk)
        se += float(((rh - r) ** 2).sum())
        n += r.numel()
        q8 = qk + r
        err_after += float(((q8 - (qk + rh)) ** 2).sum())
        err_before += float((r ** 2).sum())
        q8_energy += float((q8 ** 2).sum())
    return {"nmse": se / n / r_var, "rel_err_after": err_after / q8_energy, "rel_err_before": err_before / q8_energy}


def train_one(st, data, train_set, k, args, device):
    tr = data[(data["train_set"] == train_set) & (data["split"] == "train")]
    va = data[(data["train_set"] == train_set) & (data["split"] == "val")]
    t0 = time.time()
    f_tr, f_va = build_features(st, tr, k, device), build_features(st, va, k, device)

    # 归一化统计量:输入按通道标准化, 输出按残差的整体标准差缩放
    allq = torch.cat([q.float() for q, _ in f_tr], dim=-1)
    allr = torch.cat([r.float() for _, r in f_tr], dim=-1)
    r_var = float(allr.var())
    model = ResidualAdapter(hidden=args.hidden, kernel=args.kernel).to(device)
    model.in_mean.copy_(allq.mean(-1)[None, :, None].to(device))
    model.in_std.copy_((allq.std(-1) + 1e-5)[None, :, None].to(device))
    model.out_scale.fill_(r_var ** 0.5)
    del allq, allr

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    rng = np.random.default_rng(args.seed)
    base = evaluate(model, f_va, r_var, device)  # 初始 = 不修复
    print(f"\n[{train_set} k={k}] 参数量 {n_params(model):,} | 训练 {len(f_tr)} 条, 验证 {len(f_va)} 条 | "
          f"特征准备 {time.time() - t0:.0f}s")
    print(f"    step     0  val_nmse {base['nmse']:.4f}  特征相对误差 {base['rel_err_after']:.4f}")

    best, best_state, log = base["nmse"], None, []
    for step in range(1, args.steps + 1):
        model.train()
        x, y, m = sample_batch(f_tr, args.batch_size, args.seg_len, rng, device)
        loss = (((model(x) - y) ** 2) * m).sum() / (m.sum() * y.shape[1]) / r_var
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            ev = evaluate(model, f_va, r_var, device)
            log.append({"train_set": train_set, "k": k, "step": step, "train_nmse": loss.item(), **ev})
            flag = ""
            if ev["nmse"] < best:
                best, flag = ev["nmse"], " *"
                best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
            print(f"    step {step:5d}  train_nmse {loss.item():.4f}  val_nmse {ev['nmse']:.4f}  "
                  f"特征相对误差 {ev['rel_err_before']:.4f} -> {ev['rel_err_after']:.4f}{flag}")

    if best_state is not None:
        model.load_state_dict(best_state)
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"{train_set}_k{k}.pt")
    torch.save({"config": {"hidden": args.hidden, "kernel": args.kernel}, "state_dict": model.state_dict(),
                "train_set": train_set, "k": k, "best_val_nmse": best, "base_val_nmse": base["nmse"]}, path)
    print(f"    [保存] {path}  最佳 val_nmse {best:.4f} (补回 {100 * (1 - best):.1f}% 的残差能量), "
          f"用时 {time.time() - t0:.0f}s")
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="metadata/adapter_data.csv")
    ap.add_argument("--ckpt_dir", default="checkpoints/speechtokenizer")
    ap.add_argument("--out_dir", default="checkpoints/adapters")
    ap.add_argument("--log_csv", default="results/adapter_training_log.csv")
    ap.add_argument("--sets", nargs="+", default=["native", "mandarin"])
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--seg_len", type=int, default=150, help="训练片段长度(帧), 50 帧/秒 -> 3 秒")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--kernel", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = pd.read_csv(args.data)
    st = load_speechtokenizer(args.ckpt_dir, device)
    for p in st.parameters():
        p.requires_grad_(False)

    logs = []
    for tset in args.sets:
        for k in args.ks:
            logs += train_one(st, data, tset, k, args, device)
    pd.DataFrame(logs).to_csv(args.log_csv, index=False, encoding="utf-8")
    print(f"\n[完成] 训练日志 {args.log_csv}")


if __name__ == "__main__":
    main()
