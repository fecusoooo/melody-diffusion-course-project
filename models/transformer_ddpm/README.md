# POP909 · Transformer-DDPM

[返回项目首页](../../README.md) · [最佳权重](best.pt) · [参数、来源与校验值](manifest.json)

本目录集中保存 Transformer 的发布结果。`best.pt` 是第 **484,000 步**的验证最优权重，不是第 500,000 步；约 19.0 MiB，仅用于推理，不含优化器和随机状态。

## 生成与重建试听

| 示例 | MP3 | MIDI / JSONL |
|---|---|---|
| 从纯噪声生成，种子 17 | [试听](generation/seed_017.mp3) | [MIDI](generation/seed_017.mid) · [JSONL](generation/seed_017.jsonl) |
| 从纯噪声生成，种子 42 | [试听](generation/seed_042.mp3) | [MIDI](generation/seed_042.mid) · [JSONL](generation/seed_042.jsonl) |
| 轻噪声重建，`t=64` | [原曲 → 含噪 → 重建](reconstruction/comparison_t_064.mp3) | [重建 MIDI](reconstruction/reconstructed_t_064.mid) · [三阶段 JSONL](reconstruction/t_064.jsonl) |
| 中等噪声重建，`t=128` | [原曲 → 含噪 → 重建](reconstruction/comparison_t_128.mp3) | [重建 MIDI](reconstruction/reconstructed_t_128.mid) · [三阶段 JSONL](reconstruction/t_128.jsonl) |

生成样例不输入原曲。重建样例来自验证集《丁香花》`pop909:034@129`（数据记录小节 130–139），种子 17，与 U-Net 使用相同的原曲和含噪 token。对照音频：**0:00 原曲、0:19 含噪直接解码、0:38 重建**。使用合成键盘音色、100 BPM，不是歌手原唱；GitHub 若不能直接播放，可点击文件页的 Download raw file。

`reconstruction/` 同时提供原曲、含噪和重建的单独 MP3/MIDI。该片段在 `t=64` 时逐格还原正确；`t=128` 时，29 个原曲起音中有 16 个在正确时刻还原了正确音高。单例不代表整体效果。

## 训练与模型

- 数据：仅 POP909，训练 / 验证 / 测试片段数为 29,787 / 3,701 / 3,131；保留原有曲目级划分。
- 表示：128 格、130 个音乐类别，音高 / 延音 / 休止；独热向量映射为 −1/+1，PAD 不参与加噪、有效注意力或损失。
- 网络：6 层双向 Transformer，宽度 256、8 个注意力头、前馈维 1024；条件为音乐位置、扩散步和拍号。
- 扩散：256 步余弦高斯扩散，预测噪声，以 MSE 训练。
- 训练：RTX 4090，PyTorch 2.7.1+cu118；batch 128，AdamW，前 500 次更新预热到 `2e-4` 后保持不变，梯度裁剪 1.0，种子 7。
- 总计 500,000 次更新；在 20,000 / 100,000 / 150,000 / 200,000 步后从完整检查点续训，没有重新预热。

## 原生验证结果

固定 32 个验证曲目组，每组一个片段，验证 batch 16；每 1,000 步评估。下表为第 484,000 步，**不是独立测试结果**。起音 F1 看何时开始新音；音高还原率还要求在原曲起音位置弹对同一个音，漏弹算错。

| 噪声步 | 直接解码音高还原率 | 模型音高还原率 | 直接解码起音 F1 | 模型起音 F1 |
|---:|---:|---:|---:|---:|
| 64 | 96.67% | 98.53% | 0.964 | 0.994 |
| 128 | 26.64% | 47.30% | 0.540 | 0.815 |
| 192 | 5.27% | 4.48% | 0.474 | 0.554 |

三档平均音高还原率：模型 **50.11%**，直接解码 **42.86%**；最后一步为 50.08%。相比之前第 189,000 步的最佳分数 47.17%，按未取整分数提高约 2.93 个百分点。但重噪声档从 5.06% 降到 4.48%，平均分提高不代表每档都改善或试听更好。

## 全程曲线

![训练与验证 loss](curves/loss.png)

[下载 loss 矢量 PDF](curves/loss.pdf)

![原曲音高还原率](curves/pitch_recovery.png)

[下载音高还原率矢量 PDF](curves/pitch_recovery.pdf) · [曲线原始数据](curves/curve_data.json)

曲线覆盖完整 500,000 步，包含 5,005 条未平滑训练记录、500 次验证。它们与 U-Net 的训练 batch、原生验证 batch 不同，不能直接用两套原生曲线判定架构优劣。

## 使用本模型

所有命令都在**项目根目录**执行，安装和数据下载见项目首页：

```bash
BACKBONE=transformer_ddpm
EXP=experiments.pop909.$BACKBONE
MODEL=models/$BACKBONE/best.pt
```

随后使用首页共用的 `generate`、`reconstruct`、`validate`、`test` 命令。源代码位于 [`experiments/pop909/transformer_ddpm/`](../../experiments/pop909/transformer_ddpm/)。
