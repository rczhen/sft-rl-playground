#!/usr/bin/env bash
# Step 2 / 用 verl 的 FSDP SFT Trainer 对 Qwen3-0.6B 做监督微调
#
# 输入：step1 产出的 messages 格式 parquet（data.messages_key=messages）。
# verl 会对每条 messages 套 Qwen3 的 chat_template，并只在 assistant 那一段算 loss。
# 0.6B 很小，单卡(>=16GB)即可，多卡时把 nproc_per_node 调大即可数据并行。
set -x

SFT_DATA=${SFT_DATA:-$HOME/data/gsm8k_sft}
SAVE_DIR=${SAVE_DIR:-$HOME/ckpts/qwen3_0p6b_sft}
NPROC=${NPROC:-1}

torchrun --standalone --nnodes=1 --nproc_per_node="$NPROC" \
  -m verl.trainer.sft_trainer \
  data.train_files="$SFT_DATA/train.parquet" \
  data.val_files="$SFT_DATA/val.parquet" \
  data.messages_key=messages \
  data.max_length=1024 \
  data.micro_batch_size_per_gpu=8 \
  model.path=Qwen/Qwen3-0.6B \
  optim.lr=1e-5 \
  trainer.default_local_dir="$SAVE_DIR" \
  trainer.project_name=qwen3-gsm8k-sft \
  trainer.experiment_name=qwen3-0p6b-sft \
  trainer.total_epochs=3 \
  trainer.logger='["console"]'

# 提示：不同 verl 版本的 SFT 配置键可能略有差异（如 data.max_length / optim.lr）。
# 跑前可用 `python -m verl.trainer.sft_trainer --help` 或查看 verl/trainer/config 确认。
