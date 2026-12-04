# 项目交接文档:非标准口音在离散语音 Tokenizer 中的量化失真研究

> 用途:把这份文档连同下面列出的附件一起发给新模型,让它接着带你一步一步做。
> 写作时间:2026-12-04。当前进度:**方案评估完成,代码已写好,但一行都还没有在真实数据上跑过。数据尚未下载成功。**

---

## 0. 给新模型的开场指令(可以直接复制)

```
你是我的科研指导助手。请阅读这份交接文档和附件,然后:
1. 先确认你理解了项目目标、已做的决定、尚未验证的风险点;
2. 从"第 7 节 当前卡点与下一步"开始,一步一步带我做,每次只给我一个步骤;
3. 每一步都要解释"这一步在做什么、为什么这么做、跑完应该看到什么";
4. 我把终端输出或报错贴给你之后,再进入下一步,不要一次把后面全部给完;
5. 用中文回答,代码注释也用中文;
6. 如果你发现文档里有错误或没验证过的假设,直接指出来,不要默认它是对的。
```

**建议一起发给新模型的附件**(都在上一个对话的输出里):
- `口音离散Token失真研究_执行路线图.md`
- `scripts/00_prepare_metadata.py`(原版,依赖官网数据,目前用不上,仅供参考)
- `scripts/00b_prepare_metadata_from_hf.py`(当前使用的数据准备脚本)
- `scripts/01_preprocess_audio.py`
- `scripts/02_extract_features.py`
- `scripts/03_diagnose_stats.py`

---

## 1. 项目概述

**题目方向**:非标准口音在离散语音 Tokenizer 中的量化失真,及其对下游语音理解(ASR)的影响。采用"诊断 → 定位 → 修复"的轻量研究闭环,单卡或免费 Colab 即可完成。

**核心假设**
- 离散 Audio Tokenizer(EnCodec、SpeechTokenizer 等)训练时偏重标准发音,RVQ 码本遇到非母语口音会把偏离的音素特征强行映射或截断,造成信息丢失。
- 口音会让量化损失 $L_q$ 显著上升,失真集中在 RVQ 的某些残差层级,进而让下游 WER 上升。

**数据设计(已定)**
- 母语基线组:CMU ARCTIC,2 名发音人 **bdl(男)、slt(女)**
- 非母语实验组:L2-ARCTIC,4 名发音人
  - 中文背景:**BWC(男)、LXC(女)**
  - 印地语背景:**ASI(男)、TNI(女)**
- 文本:6 位发音人**完全相同的 30 句**(L2-ARCTIC 本来就是照着 CMU ARCTIC 的 1132 句文本朗读的,所以"相同文本"这个控制变量是天然成立的)
- 总量:6 × 30 = 180 条

**Tokenizer(已定)**:同时测试 **EnCodec**(未做语义蒸馏)和 **SpeechTokenizer**(第 1 层用 WavLM 蒸馏过语义)做对照。

**三个阶段**
1. **诊断**:算连续特征与量化后特征的 L2/MSE 距离($L_q$),证明口音组更大
2. **定位**:只保留前 1/2/4/8 层码本重构音频,算 Mel 距离和 Whisper-base 的 WER,画"层数 - ΔWER"曲线
3. **修复**:方案 A 残差补偿 MLP Adapter(<1M 参数);方案 B 口音 Prefix 提示

**评估指标**:$L_q$、码本分布偏置(JSD)、WER/PER。

---

## 2. 对原方案的评估结论

**可行性:高。** 算力需求很低,语料设计本身质量很好。
**学术性:够做一篇 workshop 级别论文或毕业设计/课程项目,不太可能直接冲顶会主赛道**,除非把下面标 ★ 的几点做扎实。

### 优点
- L2-ARCTIC 是专门作为 CMU ARCTIC 的口音对照语料设计的,并带有人工标注的音素级错误标签(替换/删除/添加),"同文本对照"成立。
- RVQ 逐层截断是 codec 领域的标准分析手段。
- 与最接近的工作(Tseng & Harwath, Interspeech 2025,研究 codec 对**噪声**的鲁棒性)相比,本项目研究的变量是**口音**,并且做逐层归因,有差异化空间。与 TokAN 等口音归一化工作也互补(它们做下游应用,本项目做上游诊断)。

### 必须修正的方法论风险(原方案没写,已在后续设计里加入)
| # | 风险 | 处理方式 |
|---|------|----------|
| ① | 两个语料库录音条件不同(CMU ARCTIC 16 kHz,L2-ARCTIC 44.1 kHz,麦克风/房间也不同),会和"口音"混在一起 | 统一重采样 + 响度归一化(-23 LUFS)+ 切首尾静音;★建议加"母语人士之间"的噪声地板对照组 |
| ② | 样本量小 | 因为文本相同,用**配对检验**(按 sentence_id 配对,Wilcoxon 符号秩),统计效力比独立样本高;进阶可用混合效应模型 |
| ③ | "第 1-2 层=语义"只对 SpeechTokenizer 成立(它显式蒸馏了 WavLM),EnCodec/DAC 没有这个监督 | 把它当作待验证假设;★同时测两种 tokenizer,对比"层数-ΔWER"曲线形状,这本身可能是个发现 |
| ④ | Whisper 对口音本身就不中立,绝对 WER 无法归因给 tokenizer | 先算未经编解码的原始音频 WER,用 **ΔWER = WER(重构) − WER(原始)** 作为核心指标 |
| ⑤ | 原方案没用上音素级金标准 | ★用 L2-ARCTIC 的错误标注,检查量化损失是否集中在"被标注为发音错误"的音素上,还是均匀惩罚整个口音(这是最有辨识度的创新点) |
| ⑥ | Adapter 训练目标没写清 | 自监督:用量化后特征回归量化前特征,不需要母语/非母语配对;★加跨口音泛化消融(中文口音上训练、印地语口音上测试) |
| ⑦ | 方案 B(embedding 级 Prefix)工程量被低估,Whisper 不原生支持注入连续前缀 | 先做简化版:用 `initial_prompt` 传文本形式的口音提示;跑通后再考虑 `decoder_inputs_embeds` 版 |

---

## 3. 已产出的文件及状态

| 文件 | 作用 | 状态 |
|------|------|------|
| `口音离散Token失真研究_执行路线图.md` | 四阶段完整手册(含代码骨架、指标表、时间规划) | 已完成 |
| `00_prepare_metadata.py` | 从**官网下载的原始数据**构建 metadata.csv | 已写,**目前用不上**(官网下不了) |
| `00b_prepare_metadata_from_hf.py` | 从 HuggingFace 镜像取音频并构建 metadata.csv | 已写,**未运行** |
| `01_preprocess_audio.py` | 重采样(24k 给 EnCodec、16k 给 SpeechTokenizer)+ 响度归一化 + 去静音 | 已写,**未运行** |
| `02_extract_features.py` | 提取两个 tokenizer 的连续/量化特征,算 $L_q$ | 已写,**未运行,最可能出 bug** |
| `03_diagnose_stats.py` | 配对 Wilcoxon、Cohen's d、箱线图 | 已写,**未运行** |

**数据流**:`00b` → `metadata.csv` + `raw_audio/` → `01` → `metadata_processed.csv` + `processed/{24k,16k}/` → `02` → `results/Lq_per_utterance.csv` + `results/codes/*.npy` → `03` → 图表与 `diagnose_summary.csv`

---

## 4. 数据获取问题(当前最大卡点)

**现象**:用户无法打开两个数据集的官网,自己搜索也下载不了。

**我查到的原因**
- **CMU ARCTIC**(festvox.org):官方下载是纯 HTTP(`http://festvox.org/cmu_arctic/packed/*.tar.bz2`),没有 HTTPS,容易被浏览器/网络拦截,服务器本身也不稳定。
- **L2-ARCTIC**(psi.engr.tamu.edu):语料托管在 **Google Drive**,需要填表,下载链接通过邮件发送;官网自己注明 reCAPTCHA 会误伤 163.com、qq.com、hotmail.com 等邮箱。官网联系人 adas@tamu.edu 表示访问有困难可以联系他。
- 注意:这是"最可能的原因",我并没有在用户的网络上验证过。

**当前绕行方案**:HuggingFace 镜像 `changelinglab/cmul2arctic-l1cls`
- 把 CMU ARCTIC 和 L2-ARCTIC 的音频打包成 parquet,音频内嵌,`load_dataset()` 一行加载,许可 CC BY-NC-4.0。
- 页面显示:约 31.4k 行,14 个说话人,7 种 L1 标签,字段包括 `audio / corpus / l1_label / speaker_id / utt_id`。
- 另一个纯 CMU ARCTIC 镜像:`MikhailT/cmu-arctic`(按说话人分的 parquet)。
- 还看到 `KoelLabs/L2Arctic`:L2-ARCTIC 脚本部分 3599 条,带 IPA 音素标注,**可能是阶段二"音素级归因"的数据来源**,尚未核实。
- 国内访问 HuggingFace 不通时:运行前设置环境变量 `HF_ENDPOINT=https://hf-mirror.com`。

### ⚠️ 这个方案里没有验证过的地方(新模型务必先核实)
1. **该镜像数据集是否真的包含 BWC / LXC / ASI / TNI / BDL / SLT 这六位**:我只看到"14 个说话人"和第一页的 BDL 样本,**没有看到完整说话人列表**。`00b` 脚本运行时会打印 `[自检] 数据集中的说话人代号`,以实际打印为准;若不匹配,就换成实际有的"2 名母语 + 2 名中文 + 2 名印地语(或其他 L1)"发音人,方法论不变。
2. **该镜像里的 `l1_label` 取值**:脚本里假设中文是 `zh`、印地语是 `hi`,这是**猜的**,需看自检输出确认。
3. **该镜像里的音频采样率**:不知道是否被统一重采样过。若被统一过,"录音条件混淆"的风险部分降低,但也要重新评估。
4. **文本提示文件**:`00b` 还要从 `http://www.festvox.org/cmu_arctic/cmuarctic.data` 下载(纯 HTTP 小文件)。这个域名正是前面打不开的那个,**可能同样被拦**。兜底:用浏览器打开该地址手动复制保存为 `cmuarctic.data`;或改用镜像数据集自带的文本字段(如果有)。
5. 该镜像是第三方重新分发的,**科研使用时论文里仍应引用原始 L2-ARCTIC 论文**(Zhao et al., Interspeech 2018, doi:10.21437/Interspeech.2018-1110)和 CMU ARCTIC(Kominek & Black, 2004)。

**兜底的官方路径**:邮件 adas@tamu.edu 说明访问困难。

---

## 5. 各脚本的已知风险(都没跑过)

- **`02_extract_features.py`**(风险最高)
  - EnCodec:`transformers` 里 `EncodecModel.encode()` 的返回字段、`audio_codes` 的形状、`model.quantizer.decode()` 期望的输入形状(通常是 `[n_q, B, T]`)我是凭记忆写的,**很可能需要按实际版本调整**。
  - SpeechTokenizer:`load_from_checkpoint`、`model.encoder`、`model.quantizer.decode` 的接口与特征形状同样没验证;权重和 config 需要另外下载(仓库:fnlp/SpeechTokenizer,地址是否仍有效也未再核实)。
  - **"连续特征 vs 量化后特征"在 SpeechTokenizer 里怎么取才对**要认真确认:它的 encoder 输出再经过 RVQ,第 1 层是蒸馏过的语义层,分层取值逻辑应在拿到模型后看源码确认。
- **`03_diagnose_stats.py`**:`boxplot(..., labels=...)` 在较新的 matplotlib 里参数名已改为 `tick_labels`,可能有警告或报错。
- **`01_preprocess_audio.py`**:每句话单独做 LUFS 归一化,极短音频测响度可能不稳定,已加 try/except;`trim top_db=30` 的阈值没调过。
- **`00_prepare_metadata.py` / `00b`**:对数据目录结构、PROMPTS 格式的假设都是猜的,脚本会打印前几条解析结果供人工核对。

---

## 6. 之后阶段的计划(尚未开始)

**阶段一(诊断)的补充**:噪声地板对照组——再取 2 名 CMU ARCTIC 母语人士(比如 clb、rms,镜像里都有),算"母语人士之间"的 $L_q$ 差异,与"母语 vs 非母语"的差异比较。

**阶段二(定位)**
1. 对 k = 1, 2, 4, 8(及全部层)截断重构;
2. 每个重构结果算 Mel 距离;
3. Whisper-base 转写,算 WER,并**先对原始音频算基线 WER**,报告 ΔWER;
4. ★音素级归因:用 L2-ARCTIC 的音素错误标注,比较"标注为错误的帧区间"与"其余区间"的量化损失;
5. ★SpeechTokenizer vs EnCodec 两条"层数-ΔWER"曲线对比。
- 注意:L2-ARCTIC 每位发音人只有约 150 句有人工标注,这 30 句里**未必都有标注**,选句时要考虑这一点(例如优先从"所有发音人共有的 100 句已标注句"里抽)。这是我之前没强调的,需要在选句阶段处理。

**阶段三(修复)**
- 方案 A:`ResidualAdapter`(Linear → ReLU → Linear + 残差),在阶段二定位出的高失真层上自监督训练,目标是逼近量化前的连续特征;消融:中文口音训练 / 印地语口音测试。要同时报告"声学距离降低"和"ΔWER 降低",两者可能不一致。
- 方案 B:先做 `initial_prompt` 文本版,再决定是否做 embedding 前缀版。

**阶段四**:码本分布偏置(JSD,按 L1 分别算)、统计与作图、写作。

**时间规划(参考)**:第 1 周 数据 + 阶段一;第 2 周 阶段二;第 3 周 阶段三;第 4 周 统计、图表、写作。

---

## 7. 当前卡点与下一步(新模型从这里开始)

**当前位置**:刚给出 `00b_prepare_metadata_from_hf.py`,用户**还没有运行**,也没有贴回任何输出。

**下一步请新模型带用户做**
1. 在用户环境装依赖:`pip install datasets soundfile pandas`(必要时先设 `HF_ENDPOINT`);
2. 运行 `00b`,把终端输出贴回来,**重点看**:
   - `[自检] 数据集中的说话人代号`
   - `[自检] 数据集中的L1标签`
   - `[交集] 六位说话人共有的句子数`
   - 末尾的分组统计表(应是 6 位 × 30 句 = 180 条)
3. 根据自检结果决定是否更换发音人、修正 L1 标签映射;
4. 解决 `cmuarctic.data` 下载问题(见第 4 节第 4 点);
5. 通过后进入 `01_preprocess_audio.py`,再到 `02`(预期要和用户一起调试 API)。

**用户的运行环境**:Colab 免费 T4 或本地单卡,具体环境尚未向用户确认过,新模型第一步可以问一下,因为 Windows 路径、CUDA 版本会影响后续命令。

---

## 8. 需要用户做的决定(尚未回答)

- 噪声地板对照组要不要做(建议做,成本很低)
- 选句时是否限定在"L2-ARCTIC 已做人工标注的句子"里(决定阶段二能不能做音素级归因,建议限定)
- 方案 B 做到哪一档(文本 prompt 版 / embedding 前缀版)
- 目标产出:课程项目、毕业设计,还是投 workshop 论文(决定工作量与严谨程度)

---

## 9. 引用与参考

- Zhao et al., *L2-ARCTIC: A Non-native English Speech Corpus*, Interspeech 2018. doi:10.21437/Interspeech.2018-1110(语料许可 CC BY-NC 4.0)
- Kominek & Black, *CMU ARCTIC databases for speech synthesis*, CMU-LTI-03-177, 2003
- Tseng & Harwath, Interspeech 2025:神经语音编解码器在噪声下的鲁棒性评测(最接近的方法模板)
- 工具:EnCodec(`facebook/encodec_24khz`)、SpeechTokenizer(fnlp)、Whisper-base、`jiwer`、`pyloudnorm`、`scipy`、`statsmodels`
