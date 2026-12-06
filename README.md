# 旋律的扰动与重建 · Melody Diffusion Course Project

北京大学《音乐与数学》课程项目。我们用 POP909 的单声部主旋律训练一个高斯扩散模型，研究两个问题：**噪声能否生成新的旋律？把真实旋律扰乱后，模型能找回起音时刻和原来的音高吗？** 本仓库提供模型代码、验证方法，以及可直接生成 MIDI 的验证最优权重。数字化样本由[数据集仓库](https://github.com/duxingzhe520/Monophonic-Music-Sample-Dataset)提供。

**Transformer 主模型：[最优权重 `pretrained/best.pt`](pretrained/best.pt)**（约 19.0 MiB）。共训练 500,000 步，每 1,000 步在同一批验证片段上评估一次。

**U-Net 对照模型：[最优权重 `pretrained/unet_ddpm/best.pt`](pretrained/unet_ddpm/best.pt)**（约 21.2 MiB，第 389,000 步）。独立训练至 500,000 步；[U-Net 曲线、结果与重建 demo](#u-net-发布版曲线与重建-demo)见下文，两种模型的权重和样例分目录保存。

## Transformer 试听样例

无需运行代码，可下载以下 MP3。以下 Transformer 样例使用 **`pretrained/best.pt`**，在 CPU 上采样，以相同的合成键盘音色、100 BPM 渲染。MIDI 和整数序列也随仓库提供，[参数及来源记录](examples/pop909/transformer_ddpm/best-484000/manifest.json)固定了模型指纹。

| 示例 | MP3 试听／下载 | MIDI 与样本序列 |
|---|---|---|
| 轻噪声重建，`t=64` | [原曲 → 含噪 → 重建](examples/pop909/transformer_ddpm/best-484000/reconstruction/comparison-t64.mp3) | [重建 MIDI](examples/pop909/transformer_ddpm/best-484000/reconstruction/reconstructed-t64.mid) · [三阶段 JSONL](examples/pop909/transformer_ddpm/best-484000/reconstruction/reconstruction-t64.jsonl) |
| 中等噪声重建，`t=128` | [原曲 → 含噪 → 重建](examples/pop909/transformer_ddpm/best-484000/reconstruction/comparison-t128.mp3) | [重建 MIDI](examples/pop909/transformer_ddpm/best-484000/reconstruction/reconstructed-t128.mid) · [三阶段 JSONL](examples/pop909/transformer_ddpm/best-484000/reconstruction/reconstruction-t128.jsonl) |
| 从纯噪声生成，种子 17 | [生成旋律](examples/pop909/transformer_ddpm/best-484000/generation/generated-seed17.mp3) | [MIDI](examples/pop909/transformer_ddpm/best-484000/generation/generated-seed17.mid) · [JSONL](examples/pop909/transformer_ddpm/best-484000/generation/generated-seed17.jsonl) |
| 从纯噪声生成，种子 42 | [生成旋律](examples/pop909/transformer_ddpm/best-484000/generation/generated-seed42.mp3) | [MIDI](examples/pop909/transformer_ddpm/best-484000/generation/generated-seed42.mid) · [JSONL](examples/pop909/transformer_ddpm/best-484000/generation/generated-seed42.jsonl) |

重建对照均选自验证集《丁香花》的 `pop909:034@129`（数据记录小节 130–139），随机种子 17。两份对照音频的 **0:00 为原曲、0:19 为含噪直接解码、0:38 为模型重建**；也可到[重建目录](examples/pop909/transformer_ddpm/best-484000/reconstruction/)单独下载各段。

GitHub 若不提供音频播放器，点击文件页的 **Download raw file** 下载后播放。

## 使用预训练模型生成旋律

在仓库根目录运行以下命令，使用 Python 3.11。Linux 上只想试听时，装 CPU 版 PyTorch 即可：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1'
python -m pip install -r requirements.txt

EXP=experiments.pop909.transformer_ddpm
MODEL=pretrained/best.pt
python -m "$EXP" generate --device cpu --checkpoint "$MODEL" \
  --meter 4/4 --seed 17 --out outputs/pop.jsonl
python tools/sample_to_midi.py --input outputs/pop.jsonl --out outputs/pop.mid
```

用 MuseScore 或支持 MIDI 的播放器打开 `outputs/pop.mid`。`--seed` 控制采样，`--meter` 可选训练中出现过的 `2/4`、`3/4`、`4/4`。生成、重建和 MIDI 导出均要求新的输出文件名，以免覆盖已有样例。权重文件的 SHA-256 为 `1fda391f6129ab34b0de98ebd98caed679dcd738b224411f6c62297875643401`。

## 从真实旋律出发重建

下载小组已处理好的 [POP909 JSONL](https://github.com/duxingzhe520/Monophonic-Music-Sample-Dataset/tree/a3708d568b2a2f97b57b41a54a4aefffa84aff6e/data/pop909)，不必另下所有原始 MIDI。固定版本和校验值如下：

```bash
mkdir -p data/pop909
curl -fL 'https://raw.githubusercontent.com/duxingzhe520/Monophonic-Music-Sample-Dataset/a3708d568b2a2f97b57b41a54a4aefffa84aff6e/data/pop909/samples.jsonl' \
  -o data/pop909/samples.jsonl
printf '%s  %s\n' c5a2c648a05391546fb8102ffa9b89a7244a12a811bba41f6972be0b373df256 data/pop909/samples.jsonl | sha256sum -c -
```

沿用上文的 `EXP` 和 `MODEL`。下面选取验证集《丁香花》的第 130–139 小节，共 29 次起音；加噪至 `t=128`，从**同一个含噪输入**比较直接解码和反向重建：

```bash
python -m "$EXP" reconstruct --checkpoint "$MODEL" --split validation \
  --sample-id 'pop909:034@129' --noise-step 128 --seed 17 --out outputs/recon.jsonl
python tools/sample_to_midi.py --input outputs/recon.jsonl --index 0 --out outputs/original.mid
python tools/sample_to_midi.py --input outputs/recon.jsonl --index 1 --out outputs/noisy.mid
python tools/sample_to_midi.py --input outputs/recon.jsonl --index 2 --out outputs/reconstructed.mid
```

三行输出依次是**原曲、含噪直接解码、模型重建**。`--noise-step 0` 逐格还原原曲；`generate` 子命令从纯噪声开始，不指定原曲。

## 模型与训练

- **旋律表示**：每段 128 格，每个四分音符 4 格。`0–127` 表示一个新音及其 MIDI 音高，`128` 表示延音，`129` 表示休止，`130` 是末尾填充。`valid_steps` 以外不加噪、不作为注意力键值、不计损失。
- **扩散过程**：将有效位置的 130 类独热向量映射到 −1/+1，按 256 步余弦日程加入高斯噪声。训练时每段随机抽一个扩散步，优化预测噪声与实际噪声之间的均方误差（MSE）。
- **去噪网络**：6 层双向 Transformer Encoder，隐藏维 256、8 个注意力头、前馈维 1024，输入区分乐段中的位置、扩散步和拍号。生成与重建使用同一个网络。
- **正式训练**：RTX 4090，PyTorch 2.7.1+cu118，batch 128，AdamW，前 500 次更新线性预热至 `2e-4` 后保持不变，梯度裁剪 1.0，种子 7。总计 500,000 次更新；分别从第 20,000、100,000、150,000、200,000 步的完整检查点续训，保留优化器、随机状态和历史最佳记录，没有重新预热。

重新训练需另装与本机驱动匹配的 CUDA 版 PyTorch。代码沿用 JSONL 的 `split`，检查同一 `group_id` 不跨集合。训练 / 验证 / 测试分别有 **29,787 / 3,701 / 3,131** 个片段，不是这么多首独立歌曲。

```bash
RUN=runs/pop909/transformer_ddpm/my-run
python -m "$EXP" train --device cuda --run-dir "$RUN" --steps 500000
# 若自己的训练中断，从最近一次已保存的更新继续：
python -m "$EXP" resume --device cuda --run-dir "$RUN"
```

新训练每 1,000 次更新和结束时验证，在运行目录写入完整 `last.pt`、`best.pt` 和 `metrics/`。这些本地文件不提交到 Git。`resume` 需要运行目录里的完整 `last.pt`；发布版 `pretrained/best.pt` 是用于生成、重建和评估的精简权重，不能代替续训检查点。

## 实际结果

以下是**发布的验证最优模型（第 484,000 步）的验证结果**。固定 32 个验证曲目组，每组抽一个片段；在相同片段和对应的噪声下比较两种方法，按曲目组平均。**起音 F1** 看新音有没有在正确时间开始；**起音位置音高准确率**还要求在原曲起音的那一格弹对同一个音，漏弹算错。

| 噪声步 | 起音 F1：直接解码 | 起音 F1：模型重建 | 音高准确率：直接解码 | 音高准确率：模型重建 |
|---:|---:|---:|---:|---:|
| 64 | 0.964 | 0.994 | 96.67% | 98.53% |
| 128 | 0.540 | 0.815 | 26.64% | 47.30% |
| 192 | 0.474 | 0.554 | 5.27% | 4.48% |

同一验证标准下，最佳成绩为 **50.11%**（第 484,000 步）；按未取整的分数计算，提高约 **2.93 个百分点**。直接解码的三档平均为 **42.86%**。相较于上一版发布模型，中等噪声（`t=128`）的音高还原率从 38.33% 升至 47.30%，而重噪声（`t=192`）从 5.06% 降至 4.48%，仍未超过直接解码。平均分提高不代表每个噪声档都改善，也不代表试听效果。

- 全程训练与验证 loss：[PNG](figures/loss.png) · [矢量 PDF](figures/loss.pdf)
- 全程原音高还原率：[PNG](figures/pitch-recovery.png) · [矢量 PDF](figures/pitch-recovery.pdf)

```bash
python -m "$EXP" validate --device cuda --checkpoint "$MODEL" --out outputs/validation.json
# 独立测试入口，默认评估全部测试片段；不用于选择模型：
python -m "$EXP" test --device cuda --checkpoint "$MODEL" --out outputs/test.json
```

验证报告包含选中样本的 ID、噪声种子和各档明细。重现上述验证数字应使用相同数据、设备类型、批量和软件环境；CPU 也能执行这些命令，但随机采样结果不保证与 CUDA 逐位相同。

## U-Net 发布版曲线与重建 demo

U-Net 单独放在 `experiments/pop909/unet_ddpm/`，训练 500,000 步后只发布第 **389,000 步**的最佳权重 [`pretrained/unet_ddpm/best.pt`](pretrained/unet_ddpm/best.pt)。它与 Transformer 的 `pretrained/best.pt` 不是同一个模型，命令入口会拒绝混用权重。U-Net 权重的 SHA-256：`2737577146e7bc1e2af7730492e1ad72eb5cddd1e8d4aece0605248f2c7eb98e`。

- **全程 loss 曲线**：[PNG](figures/pop909/unet_ddpm/loss.png) · [矢量 PDF](figures/pop909/unet_ddpm/loss.pdf)。包括训练单批次 MSE，以及三档噪声下的固定验证集 MSE；纵轴为对数刻度。
- **全程音高还原率曲线**：[PNG](figures/pop909/unet_ddpm/pitch-recovery.png) · [矢量 PDF](figures/pop909/unet_ddpm/pitch-recovery.pdf)。按曲目组平均，虚线是含噪直接解码；最佳平均分 46.38%，最后一步 45.35%。
- [曲线原始数值](figures/pop909/unet_ddpm/curve-data.json)包含 5,002 条训练记录和 500 次验证，未平滑、未补造观测值。U-Net 的 batch 为 32，Transformer 长训为 128；原生验证 batch 也不同，不能直接把两套曲线当成等预算架构比较。

| 重建条件 | MP3：原曲 → 含噪 → U-Net 重建 | 乐谱与序列文件 |
|---|---|---|
| 轻噪声 `t=64` | [试听／下载](examples/pop909/unet_ddpm/best-389000/reconstruction/comparison-t64.mp3) | [重建 MIDI](examples/pop909/unet_ddpm/best-389000/reconstruction/reconstructed-t64.mid) · [三阶段 JSONL](examples/pop909/unet_ddpm/best-389000/reconstruction/reconstruction-t64.jsonl) |
| 中等噪声 `t=128` | [试听／下载](examples/pop909/unet_ddpm/best-389000/reconstruction/comparison-t128.mp3) | [重建 MIDI](examples/pop909/unet_ddpm/best-389000/reconstruction/reconstructed-t128.mid) · [三阶段 JSONL](examples/pop909/unet_ddpm/best-389000/reconstruction/reconstruction-t128.jsonl) |

两组均使用与 Transformer demo 相同的验证片段《丁香花》`pop909:034@129`、随机种子 17；原曲和含噪序列已逐格核对一致。音频为统一合成键盘音色、100 BPM，不是原唱；播放顺序仍为 **0:00 原曲、0:19 含噪直接解码、0:38 重建**。[目录](examples/pop909/unet_ddpm/best-389000/reconstruction/)另有每段的独立 MP3/MIDI，[记录文件](examples/pop909/unet_ddpm/best-389000/manifest.json)保存模型指纹、参数和音频校验值。

这一片段原曲有 29 次起音，U-Net 在 `t=64` 时正确还原其中 27 个音高，在 `t=128` 时只有 5 个；没有筛选成完美还原的样例。它展示实际模型输出，不代表全部验证集或主观听感优于 Transformer。

按前文下载 JSONL 后，可复现 U-Net 重建：

```bash
python -m experiments.pop909.unet_ddpm reconstruct --device cpu \
  --checkpoint pretrained/unet_ddpm/best.pt --split validation \
  --sample-id 'pop909:034@129' --noise-step 128 --seed 17 \
  --out outputs/unet-reconstruction.jsonl
python tools/sample_to_midi.py --input outputs/unet-reconstruction.jsonl \
  --index 2 --out outputs/unet-reconstructed.mid
```

U-Net 同样支持 `generate`、`validate`、`test` 子命令；参数与 Transformer 入口一致，但必须指定 U-Net 权重。发布版不含优化器状态，不能代替运行目录中的完整检查点续训。

## 小批量去噪网络对照（本地实验）

`experiments/pop909/unet_ddpm/` 单独保存 1D U-Net 及其 MIT 许可，改编自 [lucidrains/denoising-diffusion-pytorch 的固定版本](https://github.com/lucidrains/denoising-diffusion-pytorch/blob/c8155b1dc622e3f1ef0d53dc6e5a570ca105bcec/denoising_diffusion_pytorch/denoising_diffusion_pytorch_1d.py)。保留残差块、时间条件、多尺度跳跃连接及注意力，增加拍号条件和各层 PAD 掩码；用 PyTorch 张量操作替代 einops，无需额外安装依赖。这是针对单声部数据的适配版，不是直接运行未修改的上游模型。

默认输入／最浅层跳跃连接宽度为 160，内部宽度为 64、128、256，避免把每格 130 维的独立含噪输入先压缩到 64 维。前期照搬输入宽度 64 的试跑存在此瓶颈，仍完整保留其结果，不因 MSE 较高而隐藏较高的短程音高还原率。该窄输入结构可用 `UnetConfig(init_width=64)` 实例化；早期试跑的配置记录未包含新增的 `init_width` 字段，读取其权重时须显式指定 64。

下载数据到上文路径后，可从仓库根目录运行：

```bash
python -m experiments.pop909.compare_backbones \
  --data data/pop909/samples.jsonl \
  --out-dir runs/pop909/backbone-compare/new-run --device cuda \
  --steps 2000 --batch-size 32 --eval-every 1000 \
  --val-groups 32 --eval-batch-size 32 --seed 7 --lr 0.0002 --warmup-steps 500
```

两个网络分别随机初始化，先 Transformer、后 U-Net 顺序运行。使用独立的随机数发生器，逐步核对同一批片段 ID、扩散步及前向噪声随机状态，并校验首末批真实含噪张量。扩散过程、损失及验证函数直接复用已有实现，不复制第二套定义。每个网络的权重、训练日志和验证报告分别写入输出目录的 `transformer/`、`unet/`，汇总在 `summary.json`；本实验不使用或覆盖已发布的 `best.pt`，也不评估测试集。

在 RTX 4090 上，FP32、相同优化器与预热设置、各 2,000 次更新的结果如下。`short-84FfQr` 为第一轮窄输入试跑，`input160-BMTOYB` 为加宽输入后的对照；两轮 Transformer 验证指标相同，表中其耗时取第二轮。

| 指标 | Transformer | U-Net：输入宽度 64 | U-Net：输入宽度 160 |
|---|---:|---:|---:|
| 参数量 | 4,971,394 | 4,647,426 | 5,532,930 |
| 训练计时（秒） | 17.90 | 36.94 | 37.94 |
| 三档验证噪声 MSE 的平均 | 0.03021 | 0.55318 | 0.07351 |
| 三档平均原音高还原率 | 18.70% | 26.88% | 13.06% |
| `t=64` 原音高还原率 | 47.05% | 68.90% | 32.78% |
| `t=128` 原音高还原率 | 7.45% | 10.64% | 4.35% |
| `t=192` 原音高还原率 | 1.60% | 1.09% | 2.04% |

训练计时含批次整理和配对校验，不含验证、存档、初始化；第二轮验证总计分别为 2.44 和 6.18 秒。参数量并非严格相等。本轮直接解码基线的三档平均为 43.25%；因验证 batch size 与历史长训不同，不应直接对照长训数字。窄输入 U-Net 的短程还原率更高，但没有速度优势；加宽输入降低了其噪声 MSE，却未提高 2,000 步时的还原率。单个随机种子和短程训练不足以判定充分训练后的质量，不能据此宣称任一架构最终更优。

## 独立 U-Net 长训

U-Net 使用独立入口和运行目录，与 Transformer 权重互不混用。默认从头训练 100,000 步，batch 32、学习率 `2e-4`、预热 500 步、梯度裁剪 1.0、种子 7；输入宽度 160，内部宽度 64/128/256。每 1,000 步和结束时评估同一组 32 个验证片段（评估 batch 32，噪声步 64/128/192），保存原子写入的完整 `last.pt`、`best.pt` 及 `metrics/`。

```bash
UNET_RUN=runs/pop909/unet_ddpm/pop-v1-100k
python -m experiments.pop909.unet_ddpm train --device cuda \
  --data data/pop909/samples.jsonl --run-dir "$UNET_RUN"
# 中断后从已保存的完整检查点恢复；--steps 表示总目标步数：
python -m experiments.pop909.unet_ddpm resume --device cuda --run-dir "$UNET_RUN" --steps 100000
```

为避免复制两套存档代码，通用训练与恢复逻辑放在 `experiments/pop909/training.py`，各网络保留自己的命令入口、架构和检查点格式。U-Net 的片段抽样、噪声、dropout 使用与小批量对照相同的分离随机流，并保存各自状态；加载错误网络的检查点会拒绝执行。Transformer 原有的训练及推理命令保持不变；它已发布的 `pretrained/best.pt` 不会被上述命令覆盖。

本地 `runs/pop909/unet_ddpm/pop-v1-100k/` 已从头训练完 100,000 步，用时约 35 分 32 秒（含验证及存档）。最佳验证更新为 **96,000**，平均原音高还原率 **43.70%**；最后一步为 **43.14%**，同一评估中的直接解码基线为 **43.25%**。完整 `best.pt` / `last.pt` 留在该目录，另导出 `pretrained/best.pt` 供推理，**未替换或上传覆盖 Transformer 的发布权重**。

| 噪声步 | 直接解码：音高还原率 | U-Net 最佳：音高还原率 | 直接解码：起音 F1 | U-Net 最佳：起音 F1 |
|---:|---:|---:|---:|---:|
| 64 | 96.79% | 89.13% | 0.957 | 0.991 |
| 128 | 28.15% | 36.76% | 0.540 | 0.860 |
| 192 | 4.81% | 5.21% | 0.479 | 0.587 |

这个结果显示中等噪声下的重建收益，但三档平均仅略高于直接解码，轻噪声下还会改错音高；单次验证不能代表听感或架构的普遍优劣。此次使用 batch 32，而历史 Transformer 长训使用 batch 128，不能直接用步数相同的两个历史分数判定谁收敛更快。新 GPU 运行的第 2,000 步得分为 12.12%，与之前短跑的 13.06% 不逐位一致，但验证片段和直接解码基线完全一致；本次是相同规则下重新初始化的独立训练，不是接着短跑检查点续训。

### 续训到 500,000 步

从上述第 100,000 步的完整 `last.pt` 继续训练 400,000 步，所有设置保持不变，并将原有最佳权重与验证记录一起复制到独立目录 `runs/pop909/unet_ddpm/pop-v1-500k/`，原 10 万步实验未覆盖。本轮续训用时约 **2 小时 23 分 12 秒**（含验证和存档）。

全程最佳更新是 **389,000**，平均原音高还原率 **46.38%**，高于续训前最佳的 43.70%；第 500,000 步为 45.35%。本地运行目录的完整 `best.pt` 保留第 389,000 步，`last.pt` 保留第 500,000 步供恢复训练。精简后的推理权重已单独发布到 [`pretrained/unet_ddpm/best.pt`](pretrained/unet_ddpm/best.pt)，没有替换 Transformer。完整优化器状态、所有训练检查点仍只留在本地。

| 噪声步 | 直接解码：音高还原率 | U-Net 第 389,000 步：音高还原率 | 直接解码：起音 F1 | U-Net 第 389,000 步：起音 F1 |
|---:|---:|---:|---:|---:|
| 64 | 96.79% | 93.25% | 0.957 | 0.997 |
| 128 | 28.15% | 39.49% | 0.540 | 0.852 |
| 192 | 4.81% | 6.39% | 0.479 | 0.574 |


## 项目入口与来源

- [`experiments/pop909/transformer_ddpm/`](experiments/pop909/transformer_ddpm/)：训练、恢复、验证、测试、生成与重建；[`experiments/pop909/data.py`](experiments/pop909/data.py) 负责 POP909 数据划分检查。其他模型可以放在同级目录。
- [`tools/`](tools/)：旋律格式检查与 MIDI 导出，沿用[小组数据集仓库的工具与编码约定](https://github.com/duxingzhe520/Monophonic-Music-Sample-Dataset/tree/a3708d568b2a2f97b57b41a54a4aefffa84aff6e/tools)。原始音乐来自 [POP909-Dataset](https://github.com/music-x-lab/POP909-Dataset)，本仓库不重新分发原始乐谱或数据集。
- 方法参考：[Ho 等，Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)；[Vaswani 等，Attention Is All You Need](https://arxiv.org/abs/1706.03762)。
