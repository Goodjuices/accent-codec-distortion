# Accent-Induced Distortion in Discrete Speech Tokenizers

Do neural speech tokenizers lose more information on non-native (L2) English than on native English? Where in the residual vector quantizer (RVQ) does the loss happen, does it hurt downstream speech recognition, and can a small adapter repair it?

Course final project (deliverable: a 10-minute video). All experiments run on one RTX 3060 Laptop GPU.

## Main findings

1. **Hidden confound: recording noise.** L2-ARCTIC recordings are about 20 dB noisier than CMU ARCTIC (median rough SNR 22–33 dB vs. 42–60 dB), and most of that noise sits below 500 Hz. Without controlling it, about half of the apparent "accent" gap is noise. We add L2-shaped noise to native speech until the SNR matches (the *noise-matched native* control).
2. **Feature level (stage 1).** After noise matching, SpeechTokenizer's relative quantization loss is **10.0% higher** on L2 speech (95% CI 9.4–10.6%). All 4 L2 speakers are above all 4 native speakers (speaker permutation p = 0.029, the smallest possible with 8 speakers). EnCodec shows no accent effect (−1.6%, speaker permutation p = 0.69); its loss differs more between native speakers than between groups.
3. **ASR level (stage 2).** Keeping only the first k RVQ layers and transcribing with Whisper-small, both tokenizers hurt L2 speech more. But at equal damage to native speech, SpeechTokenizer hurts L2 far more: with only its first (semantic) layer, native ΔWER is 4.7 points while L2 ΔWER is 28.5 points.
4. **Repair (stage 3).** An 870k-parameter residual adapter recovers about 20% of the missing residual in feature space either way, but it helps ASR only when trained on the same accent: a Mandarin-trained adapter cuts ΔWER by 8–9 points for the Mandarin speakers it saw in training, by about 3 points (CI includes 0) for two unseen Mandarin speakers, and not at all for Hindi speakers. A native-trained adapter does not help L2 speech. Lower feature error did not mean better recognition.

## Data

| Group | Speakers | Corpus |
|---|---|---|
| Native, main | BDL (M), SLT (F) | CMU ARCTIC |
| Native, control | RMS (M), CLB (F) | CMU ARCTIC |
| L2, Mandarin L1 | BWC (M), LXC (F) | L2-ARCTIC |
| L2, Hindi L1 | ASI (M), TNI (F) | L2-ARCTIC |
| L2, Mandarin L1, unseen (adapter test only) | TXHC (M), NCC (F) | L2-ARCTIC |

- Test set: the same 100 ARCTIC prompts for every speaker (random, seed 42).
- Adapter training: 600 other prompts (540 train / 60 validation), no overlap with the test set.
- Audio comes from the Hugging Face mirror `changelinglab/cmul2arctic-l1cls` (all audio already at 16 kHz). Prompt text comes from `MikhailT/cmu-arctic`.
- Audio is **not** stored in this repo (CC BY-NC 4.0). The scripts download it into `data/`.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 0 | `00a_inspect_hf_dataset.py` | Check the mirror: speakers, L1 labels, text field, sample rate |
| 0 | `00b_prepare_metadata_from_hf.py` | Download 8 speakers × 100 prompts, write `metadata/metadata.csv` |
| 0 | `01b_check_noise_floor.py` | Rough SNR per utterance (95th − 5th percentile frame energy) |
| 0 | `01c_plot_noise.py` | Spectrogram and SNR figures |
| 0 | `01d_make_noisy_native.py` | Noise-matched native control + SNR sweep (40/30/25/20 dB) |
| 0 | `01_preprocess_audio.py` | 7 kHz low-pass, trim silence, −23 LUFS; 16 kHz and 24 kHz copies |
| 1 | `02a_probe_models.py` | Check tokenizer APIs and tensor shapes on 2 files |
| 1 | `02_extract_features.py` | Continuous vs. quantized encoder features, relative loss per first-k layers |
| 1 | `03_diagnose_stats.py` | Sentence-paired contrasts, bootstrap CIs, speaker permutation test |
| 2 | `04_reconstruct_and_asr.py` | Decode from the first k layers, Whisper-small, WER and Mel distance |
| 2 | `05_stage2_stats.py` | Clipped ΔWER, accent gap, equal-damage comparison |
| 3 | `06_prepare_adapter_data.py` | Adapter training data (native + matched noise vs. Mandarin) |
| 3 | `07_train_adapter.py` | Train 4 adapters: {native, Mandarin} × k ∈ {1, 2} |
| 3 | `08_eval_adapter.py` | Adapter ΔWER on the test set |
| 3 | `09_unseen_mandarin_speakers.py` | Adapter ΔWER on two unseen Mandarin speakers |

Shared code for stage 3 is in `scripts/adapter_lib.py`. The original untested data script is kept in `scripts/legacy/`.

### Reproduce

```bash
conda create -n accent python=3.10 -y
conda activate accent
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python scripts/00a_inspect_hf_dataset.py
python scripts/00b_prepare_metadata_from_hf.py --n_sentences 100
python scripts/01_preprocess_audio.py --metadata metadata/metadata.csv --out_csv metadata/metadata_processed.csv
python scripts/01b_check_noise_floor.py
python scripts/01c_plot_noise.py
python scripts/01d_make_noisy_native.py
python scripts/01_preprocess_audio.py          # all 2800 files incl. noisy copies
python scripts/02a_probe_models.py
python scripts/02_extract_features.py
python scripts/03_diagnose_stats.py
python scripts/04_reconstruct_and_asr.py
python scripts/05_stage2_stats.py
python scripts/06_prepare_adapter_data.py
python scripts/07_train_adapter.py
python scripts/08_eval_adapter.py
python scripts/09_unseen_mandarin_speakers.py
```

Total GPU time is under one hour on an RTX 3060 Laptop.

## Methods notes

- **Quantization loss** is relative: ‖e − q‖² / ‖e‖², where e is the encoder output and q its RVQ reconstruction from the first k layers. Raw MSE depends on feature scale, so it is reported only for reference.
- **EnCodec**: `facebook/encodec_24khz` via transformers, `bandwidth=24.0` (32 layers, 0.75 kbps each). Without `bandwidth`, `encode()` silently uses 1.5 kbps (2 layers).
- **SpeechTokenizer**: `fnlp/SpeechTokenizer`, `speechtokenizer_hubert_avg` (8 layers, 0.5 kbps each; layer 1 is distilled from HuBERT).
- **Contrasts** are paired by sentence on log loss, with 2000 bootstrap resamples over sentences. Because accent varies across speakers, not sentences, every accent claim is also checked with an exact speaker permutation test (70 splits of 8 speakers; smallest two-sided p = 2/70 ≈ 0.029). Sentence-level p-values alone are misleading: for EnCodec the Wilcoxon p is near 0 while the speaker test gives p = 0.69.
- **ΔWER** = WER(reconstructed) − WER(original), per utterance against its own original, so Whisper's own accent bias cancels. Errors per utterance are clipped at the reference length, because 6 of 13,200 transcriptions (all EnCodec) fell into repetition loops of up to ~440 words. Unclipped values are also saved.
- **Adapter**: 3 Conv1d layers (kernel 5, hidden 128, 869,632 parameters). Input: first-k-layer features; target: the missing residual q₈ − q_k; self-supervised MSE; last layer initialised to zero; best step chosen on validation.

## Limitations

- Only 8 test speakers (4 per group) and 2 unseen Mandarin speakers; speaker-level tests have little power.
- One ASR model (Whisper-small); Whisper is itself less accurate on L2 speech (14.7% vs. 3.1% WER on original audio).
- The SNR measure is rough (frame-energy percentiles). The noise added to native speech is stationary, shaped noise, not real recorded room noise.
- The mirror had already resampled L2-ARCTIC from 44.1 kHz to 16 kHz; we could not check how.
- Adapters overfit quickly (best validation step ≈ 500 of 4000) and were not tuned further.

## Outputs

- `results/lq_per_utterance.csv`, `results/stats_contrasts.csv`, `results/stats_by_layer.csv` — stage 1
- `results/asr_per_item.csv`, `results/wer_summary.csv`, `results/stage2_delta_wer.csv` — stage 2
- `results/adapter_eval.csv`, `results/adapter_generalization.csv` — stage 3
- `results/figures/` — all figures used in the video

## Citations

- G. Zhao et al., "L2-ARCTIC: A Non-native English Speech Corpus," Interspeech 2018.
- J. Kominek and A. W. Black, "The CMU Arctic speech databases," 5th ISCA Speech Synthesis Workshop, 2004.
- A. Défossez et al., "High Fidelity Neural Audio Compression" (EnCodec), TMLR 2023.
- X. Zhang et al., "SpeechTokenizer: Unified Speech Tokenizer for Speech Language Models," ICLR 2024.
- A. Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision" (Whisper), ICML 2023.