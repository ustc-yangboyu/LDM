# Latent Diffusion Model (LDM) 操作手册

## 项目简介

本项目实现了一个基于 Diffusion Transformer (DiT) 或 UNet 的 Latent Diffusion Model，支持图像生成任务。

### 项目结构

```
LDM/
├── configs/            # 配置文件
│   └── default.yaml
├── dataset/            # 训练图像数据集
├── latent_img/         # VAE编码的隐空间图像缓存
├── model/              # 模型 checkpoints 保存目录
├── sd-vae-ft-mse/      # VAE 模型权重
├── scripts/            # 核心脚本
│   ├── train.py        # 训练脚本
│   ├── inference.py    # 推理脚本
│   └── encode_dataset.py
├── src/                # 源代码
│   ├── model/         # 模型定义 (DiT, UNet, Attention, Diffusion)
│   ├── data/          # 数据加载与处理
│   ├── training/       # 训练器、优化器、学习率调度器
│   ├── inference/      # 采样器 (DDPM, DDIM)
│   └── utils/          # 工具函数
├── tests/              # 单元测试
├── Show.py            # 训练可视化动画类
├── requirements.txt
└── environment.yml
```

---

## 环境配置

### 方式一：使用 conda

```bash
conda env create -f environment.yml
conda activate ldm
```

### 方式二：使用 pip

```bash
pip install -r requirements.txt
```

### 预训练 VAE 模型

项目使用 `sd-vae-ft-mse` 作为 VAE encoder/decoder。该模型应放在项目根目录的 `sd-vae-ft-mse/` 文件夹中。可通过 `diffusers` 库自动下载：

```python
from diffusers import AutoencoderKL
vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse")
vae.save_pretrained("./sd-vae-ft-mse")
```

---

## 数据准备

### 准备训练图像

将训练图像放入 `dataset/` 目录。支持的格式：`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`。

### 预编码数据集（可选）

首次训练时会自动编码。如果想预先编码以加速训练：

```bash
python scripts/encode_dataset.py \
    --vae_path ./sd-vae-ft-mse \
    --data_dir ./dataset \
    --save_dir ./latent_img \
    --device cuda
```

编码后的 latents 会缓存到 `latent_img/` 目录。

---

## 模型训练

### 基本用法

```bash
python scripts/train.py \
    --data_dir ./dataset \
    --vae_path ./sd-vae-ft-mse \
    --save_dir ./model \
    --batch_size 2 \
    --num_epochs 100
```

### 完整参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | `dit` | 模型架构：`dit` 或 `unet` |
| `--data_dir` | `./dataset` | 训练图像目录 |
| `--vae_path` | `./sd-vae-ft-mse` | VAE 模型路径 |
| `--save_dir` | `./model` | checkpoint 保存目录 |
| `--log_dir` | `./logs` | 日志目录 |
| `--latent_dir` | `./latent_img` | latent 缓存目录 |
| `--batch_size` | `2` | 批次大小 |
| `--num_epochs` | `100` | 训练轮数 |
| `--accumulate_steps` | `64` | 梯度累积步数 |
| `--lr` | `3e-4` | 学习率 |
| `--weight_decay` | `1e-5` | 权重衰减 |
| `--num_workers` | `0` | DataLoader 工作进程数 |
| `--device` | `cuda` | 设备：`cuda` 或 `cpu` |
| `--resume` | `None` | 从 checkpoint 恢复训练 |
| `--save_interval` | `10` | 每 N 轮保存一次 checkpoint |
| `--test_split` | `0.015` | 测试集比例 |

### DiT 模型参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--dit_hidden_dim` | `384` | DiT 隐藏层维度 |
| `--dit_depth` | `12` | DiT block 数量 |
| `--dit_num_heads` | `6` | 注意力头数 |

### UNet 模型参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--time_embed_dim` | `512` | 时间嵌入维度 |
| `--max_step` | `1000` | 最大扩散步数 |
| `--num_groups` | `8` | GroupNorm 组数 |

### 从 checkpoint 恢复训练

```bash
python scripts/train.py \
    --resume ./model/checkpoint_epoch_50.pth \
    --num_epochs 100
```

---

## 推理生成

### 基本用法

```bash
python scripts/inference.py \
    --checkpoint ./model/final_model.pth \
    --output_dir ./output \
    --num_samples 4
```

### 完整参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--vae_path` | `./sd-vae-ft-mse` | VAE 模型路径 |
| `--checkpoint` | (必填) | 模型 checkpoint 路径 |
| `--output_dir` | `./output` | 输出目录 |
| `--num_samples` | `1` | 生成样本数量 |
| `--sampler` | `ddpm` | 采样方法：`ddpm` 或 `ddim` |
| `--ddim_steps` | `50` | DDIM 采样步数 |
| `--eta` | `0.0` | DDIM 的 eta 参数 |
| `--latent_h` | `64` | 隐空间图像高度 |
| `--latent_w` | `64` | 隐空间图像宽度 |
| `--max_step` | `1000` | 最大扩散步数 |
| `--time_embed_dim` | `512` | 时间嵌入维度 |
| `--num_groups` | `8` | GroupNorm 组数 |
| `--device` | `cuda` | 设备 |

### DDIM 加速采样

```bash
python scripts/inference.py \
    --checkpoint ./model/final_model.pth \
    --sampler ddim \
    --ddim_steps 50 \
    --num_samples 4
```

---

## 测试

### 运行所有测试

```bash
pytest tests/ -v
```

### 运行特定测试

```bash
pytest tests/test_dit.py -v
pytest tests/test_diffusion.py -v
pytest tests/test_attention.py -v
```

---

## 配置说明

编辑 `configs/default.yaml` 可修改默认配置：

```yaml
model:
  use_dit: true
  dit:
    hidden_dim: 384
    depth: 12
    num_heads: 6

training:
  batch_size: 2
  num_epochs: 100
  lr: 0.0003

inference:
  sampler: ddpm
  ddim_steps: 50
```

---

## 注意事项

1. **GPU 内存**：DiT 模型推荐 16GB VRAM，UNet 可在更少显存下运行
2. **梯度累积**：默认 `accumulate_steps=64`，有效 batch size = 2 × 64 = 128
3. **数据编码**：首次训练时自动编码，后续使用缓存
4. **模型选择**：DiT 在 16GB VRAM 下性能更好，推荐使用
