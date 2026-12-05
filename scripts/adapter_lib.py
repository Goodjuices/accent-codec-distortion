# -*- coding: utf-8 -*-
"""
阶段3 公用代码:残差补偿 Adapter 的模型定义、模型加载、导入编号开头的脚本、Whisper 批量转写

Adapter 思路(简化版):
    SpeechTokenizer 只保留前 k 层码本时, 得到量化特征 q_k;用满 8 层时是 q_8。
    Adapter 只看 q_k, 预测缺失的残差 r = q_8 - q_k, 然后把 q_k + r_hat 送进 SpeechTokenizer 的解码器。
    训练是自监督的:只需要音频本身, 不需要任何文本或口音标签。
网络:3 层一维卷积(卷积核 5, 每层看前后各 2 帧 = 约 ±40 ms 的上下文), 隐藏维度 128, 约 87 万参数。
    最后一层初始化为 0 -> 训练开始时 Adapter 输出 0, 等价于"不修复", 训练只会在此基础上改进。
"""
import importlib.util
import os

import numpy as np
import torch
from torch import nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def import_script(filename):
    """导入文件名以数字开头的脚本(如 01_preprocess_audio.py), 复用其中的函数"""
    path = os.path.join(SCRIPT_DIR, filename)
    spec = importlib.util.spec_from_file_location(filename.replace(".py", "").replace("-", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_speechtokenizer(ckpt_dir, device):
    from speechtokenizer import SpeechTokenizer
    d = os.path.join(ckpt_dir, "speechtokenizer_hubert_avg")
    return SpeechTokenizer.load_from_checkpoint(
        os.path.join(d, "config.json"), os.path.join(d, "SpeechTokenizer.pt")).to(device).eval()


def codes_to_tensor(codes_np, device):
    """int16 [n_q, T] -> LongTensor [n_q, 1, T]"""
    return torch.from_numpy(codes_np.astype(np.int64))[:, None, :].to(device)


class ResidualAdapter(nn.Module):
    def __init__(self, dim=1024, hidden=128, kernel=5):
        super().__init__()
        p = kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(dim, hidden, kernel, padding=p), nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel, padding=p), nn.GELU(),
            nn.Conv1d(hidden, dim, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        # 输入/输出的归一化统计量, 训练前用训练集算好写进来, 随模型一起保存
        self.register_buffer("in_mean", torch.zeros(1, dim, 1))
        self.register_buffer("in_std", torch.ones(1, dim, 1))
        self.register_buffer("out_scale", torch.ones(1))

    def forward(self, q_k):
        """q_k: [B, 1024, T] -> 预测的残差 r_hat: [B, 1024, T]"""
        return self.net((q_k - self.in_mean) / self.in_std) * self.out_scale


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def load_adapter(path, device):
    ck = torch.load(path, map_location=device)
    m = ResidualAdapter(**ck["config"]).to(device)
    m.load_state_dict(ck["state_dict"])
    return m.eval(), ck


class WhisperTranscriber:
    def __init__(self, name="openai/whisper-small", device="cuda", batch_size=16):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.bs = batch_size
        self.processor = WhisperProcessor.from_pretrained(name)
        self.model = WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=self.dtype).to(device).eval()

    @torch.no_grad()
    def __call__(self, wavs):
        """wavs: 16 kHz numpy 数组列表 -> 转写文本列表(顺序不变)"""
        order = np.argsort([len(w) for w in wavs])
        out = [None] * len(wavs)
        for b in range(0, len(order), self.bs):
            idx = order[b:b + self.bs]
            enc = self.processor([wavs[i] for i in idx], sampling_rate=16000,
                                 return_tensors="pt", return_attention_mask=True)
            ids = self.model.generate(enc.input_features.to(self.device, self.dtype),
                                      attention_mask=enc.attention_mask.to(self.device),
                                      language="en", task="transcribe")
            texts = self.processor.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            for i, t in zip(idx, texts):
                out[i] = t.strip()
        return out
