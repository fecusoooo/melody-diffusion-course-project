# 旋律的扰动与重建 · Melody Diffusion Course Project

北京大学《音乐与数学》课程项目。使用 POP909 的单声部旋律研究随机加噪、扩散生成和反向重建。两种去噪网络共用音乐编码与高斯扩散过程，模型权重、曲线和试听结果按模型统一归档；数字化样本来自[数据集仓库](https://github.com/duxingzhe520/Monophonic-Music-Sample-Dataset)。

## 先看结果或试听

| 模型发布包 | 最佳权重 | 从纯噪声生成 | 中等噪声重建对照 |
|---|---|---|---|
| [Transformer-DDPM](models/transformer_ddpm/README.md) | [best.pt](models/transformer_ddpm/best.pt) | [MP3](models/transformer_ddpm/generation/seed_017.mp3) | [MP3](models/transformer_ddpm/reconstruction/comparison_t_128.mp3) |
| [U-Net-DDPM](models/unet_ddpm/README.md) | [best.pt](models/unet_ddpm/best.pt) | [MP3](models/unet_ddpm/generation/seed_017.mp3) | [MP3](models/unet_ddpm/reconstruction/comparison_t_128.mp3) |

每个模型页面包含自己的训练配置、实际结果、loss 曲线、音高还原率曲线和全部样例链接。MP3 使用合成键盘音色、100 BPM，不是歌手原唱；GitHub 若不能直接播放，点击文件页的 **Download raw file** 下载。

## 统一目录结构

```text
models/
├── transformer_ddpm/
│   ├── best.pt
│   ├── README.md
│   ├── manifest.json
│   ├── curves/
│   ├── generation/
│   └── reconstruction/
└── unet_ddpm/
    ├── best.pt
    ├── README.md
    ├── manifest.json
    ├── curves/
    ├── generation/
    └── reconstruction/
```

- `best.pt`：该模型唯一的发布权重，不含优化器或随机状态；模型步数、SHA-256 和参数记在 `manifest.json`。
- `curves/`：统一为 `loss.png/pdf`、`pitch_recovery.png/pdf`、`curve_data.json`。
- `generation/`：按随机种子命名，例如 `seed_017.jsonl`、`seed_017.mid`、`seed_017.mp3`。没有原曲输入。
- `reconstruction/`：原曲为 `original.mid/mp3`；按噪声步命名，例如 `t_064.jsonl`、`noisy_t_064.mid/mp3`、`reconstructed_t_064.mid/mp3`、`comparison_t_064.mp3`。JSONL 三行依次为原曲、含噪、重建。

`experiments/pop909/<model>/` 保存各模型代码和命令入口，`experiments/pop909/` 下的公共模块负责数据、训练和推理。`tools/` 保存通用 MIDI 工具。完整训练检查点与日志仍保留在本地 `runs/pop909/<model>/`，不提交到仓库。旧的顶层 `pretrained/`、`figures/`、`examples/` 已迁入上述发布包，不保留重复副本；后续以本页新链接为准。

## 安装与选择模型

以下命令均在**项目根目录**执行，使用 Python 3.11。仅做本地试听可以安装 CPU 版 PyTorch：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1'
python -m pip install -r requirements.txt

# 改为 transformer_ddpm 即选择另一模型；后面的命令完全相同。
BACKBONE=unet_ddpm
EXP=experiments.pop909.$BACKBONE
MODEL=models/$BACKBONE/best.pt
OUT=outputs/$BACKBONE
```

两个模型入口会校验权重格式，不允许交叉加载。发布权重的步数分别为 Transformer **484,000**、U-Net **389,000**，都是各自 500,000 步训练范围内的验证最优结果，不是最后一步。

## 从纯噪声生成

不需要下载训练数据：

```bash
python -m "$EXP" generate --device cpu --checkpoint "$MODEL" \
  --meter 4/4 --seed 17 --out "$OUT/generation/seed_017.jsonl"
python tools/sample_to_midi.py --input "$OUT/generation/seed_017.jsonl" \
  --out "$OUT/generation/seed_017.mid"
```

MIDI 可用 MuseScore 或支持 MIDI 的播放器打开。拍号支持 `2/4`、`3/4`、`4/4`；`--seed` 控制采样。输出文件必须是新文件名，避免覆盖已有样例。仓库中的 MP3 是提前渲染好的试听版本。

## 下载用于重建与训练的数据

下载固定版本的预处理 JSONL，不必另外下载全部原始 MIDI：

```bash
mkdir -p data/pop909
curl -fL 'https://raw.githubusercontent.com/duxingzhe520/Monophonic-Music-Sample-Dataset/a3708d568b2a2f97b57b41a54a4aefffa84aff6e/data/pop909/samples.jsonl' \
  -o data/pop909/samples.jsonl
printf '%s  %s\n' c5a2c648a05391546fb8102ffa9b89a7244a12a811bba41f6972be0b373df256 data/pop909/samples.jsonl | sha256sum -c -
```

沿用曲目级 `split`：训练 / 验证 / 测试分别为 **29,787 / 3,701 / 3,131** 个片段。同一曲目的片段不跨集合，程序也会核对数据指纹。每段 128 格，四格为一个四分音符；`0–127` 为音高、`128` 为延音、`129` 为休止、`130` 为填充，填充不参与有效加噪或损失。

## 重建与评估

从相同验证片段《丁香花》`pop909:034@129`（数据记录小节 130–139）加噪后重建：

```bash
python -m "$EXP" reconstruct --device cpu --checkpoint "$MODEL" \
  --split validation --sample-id 'pop909:034@129' --noise-step 128 --seed 17 \
  --out "$OUT/reconstruction/t_128.jsonl"
python tools/sample_to_midi.py --input "$OUT/reconstruction/t_128.jsonl" \
  --index 2 --out "$OUT/reconstruction/reconstructed_t_128.mid"
```

MIDI 索引 0、1、2 分别为原曲、含噪直接解码、模型重建。`--noise-step 0` 做无噪声恒等性检查。已发布对照 MP3 的时间顺序统一为 **0:00 原曲 → 0:19 含噪 → 0:38 重建**；单例不代表整个验证集或听感。

```bash
python -m "$EXP" validate --device cpu --checkpoint "$MODEL" --out "$OUT/validation.json"
# 模型与超参数确定后才使用独立测试集；不用于选择最佳权重。
python -m "$EXP" test --device cpu --checkpoint "$MODEL" --out "$OUT/test.json"
```

原生验证使用固定的 32 个曲目组、噪声步 64/128/192，按曲目组平均。Transformer 和 U-Net 的训练 batch、原生验证 batch 不同，不能直接把两个模型页面上的分数当作等预算架构比较。验证结果不等于测试结果，噪声 MSE、音高还原率、起音 F1 也不等于试听质量。

## 重新训练与续训

先安装与驱动匹配的 CUDA 版 PyTorch，再使用独立的新运行目录：

```bash
RUN=runs/pop909/$BACKBONE/new-run
python -m "$EXP" train --device cuda --run-dir "$RUN" --steps 500000
python -m "$EXP" resume --device cuda --run-dir "$RUN" --steps 500000
```

`--steps` 为总更新目标，不是增加的步数。默认 batch：Transformer 128、U-Net 32；其余配置和历史结果见各模型页面。每 1,000 步验证并保存完整 `last.pt`、`best.pt` 和 `metrics/`；恢复训练需要运行目录的完整检查点，不能使用 `models/` 下的精简权重。

小批量配对对照入口为 `python -m experiments.pop909.compare_backbones`，例如：

```bash
python -m experiments.pop909.compare_backbones --data data/pop909/samples.jsonl \
  --out-dir runs/pop909/backbone-compare/new-run --device cuda \
  --steps 2000 --batch-size 32 --eval-every 1000 \
  --val-groups 32 --eval-batch-size 32 --seed 7 --lr 0.0002 --warmup-steps 500
```

## 来源与参考

- 数据与编码工具：[Monophonic-Music-Sample-Dataset](https://github.com/duxingzhe520/Monophonic-Music-Sample-Dataset/tree/a3708d568b2a2f97b57b41a54a4aefffa84aff6e)，原始音乐来自 [POP909-Dataset](https://github.com/music-x-lab/POP909-Dataset)。仓库仅附量化片段作实验对照，不打包完整数据集或歌手原唱。
- U-Net：[lucidrains/denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch/blob/c8155b1dc622e3f1ef0d53dc6e5a570ca105bcec/denoising_diffusion_pytorch/denoising_diffusion_pytorch_1d.py)，适配说明与 MIT 许可位于 [`experiments/pop909/unet_ddpm/`](experiments/pop909/unet_ddpm/)。
- 方法：[Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)；[Attention Is All You Need](https://arxiv.org/abs/1706.03762)。
