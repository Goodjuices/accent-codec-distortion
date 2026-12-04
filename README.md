# Accent-Induced Quantization Distortion in Discrete Speech Tokenizers

Do neural audio codecs (EnCodec, SpeechTokenizer) lose more information on non-native (L2) accented English than on native English, which RVQ layers does that loss sit in, and does it hurt downstream ASR?

Course final project (deliverable: a 10-minute video).

## Scope

| Stage | What | Status |
|---|---|---|
| 1. Diagnose | Quantization loss Lq (continuous vs. RVQ-quantized encoder features), native vs. L2, paired by sentence | not started |
| 2. Locate | Reconstruct with the first k = 1, 2, 4, 8, all RVQ layers; Mel distance and ΔWER (Whisper-base) per k | not started |
| 3. Mitigate (simplified) | Small residual MLP adapter on quantized features, trained self-supervised to approach the continuous features | not started |

## Data

- Native: CMU ARCTIC (bdl, slt; noise-floor control: clb, rms)
- Non-native: L2-ARCTIC (Mandarin L1: BWC, LXC; Hindi L1: ASI, TNI)
- Same 30 sentence prompts for every speaker

Audio is **not** stored in this repo (CC BY-NC 4.0). Scripts download/prepare it into `data/` locally.

## Pipeline

```
scripts/00a_inspect_hf_dataset.py   check the HF mirror: speakers, L1 labels, text field, sample rate
scripts/00b_...                     build metadata.csv (to be written after 00a)
scripts/01_preprocess_audio.py      band-limit + resample + trim + loudness-normalize
scripts/02_extract_features.py      continuous vs. quantized features, Lq per utterance
scripts/03_diagnose_stats.py        paired Wilcoxon, effect size, plots
```

## Environment

Windows laptop, RTX 3060 (6 GB), Python 3.10, conda.

```bash
conda create -n accent python=3.10 -y
conda activate accent
# PyTorch with CUDA: see the setup step in notes/
pip install -r requirements.txt
```

## Citations

- Zhao et al., *L2-ARCTIC: A Non-native English Speech Corpus*, Interspeech 2018.
- Kominek & Black, *The CMU Arctic speech databases*, 2004.
- Défossez et al., *High Fidelity Neural Audio Compression* (EnCodec), 2022.
- Zhang et al., *SpeechTokenizer: Unified Speech Tokenizer for Speech Language Models*, ICLR 2024.
