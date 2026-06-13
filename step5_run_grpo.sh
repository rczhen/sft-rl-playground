#!/usr/bin/env bash
# Step 5 / 用 verl 对"SFT 后的 Qwen3-0.6B"做 GRPO（RLVR）
#
# 关键配置：
#   algorithm.adv_estimator=grpo        -> 走 GRPO（组内相对优势，无需 critic/价值模型，比 PPO 省一个模型）
#   actor_rollout_ref.rollout.n=8       -> 每个 prompt 采样 8 条，构成 GRPO 的一"组"（必须 >1）
#   actor_rollout_ref.rollout.name=vllm -> 用 vLLM 做高效采样
#   custom_reward_function.path/name    -> 指向 step4 的可验证奖励函数
#   actor_rollout_ref.model.path        -> SFT 产出、已合并成 HF 格式的权重目录（见 README）
#
# 0.6B 单卡(>=24GB)即可：tp=1、n_gpus_per_node=1。多卡可调大 n_gpus_per_node。
set -x

RL_DATA=${RL_DATA:-$HOME/data/gsm8k_rl}
# 填 SFT 之后、已转成 HF 格式的权重目录；若想跳过 SFT 直接在原始模型上 RL，填 Qwen/Qwen3-0.6B
ACTOR_MODEL=${ACTOR_MODEL:-$HOME/ckpts/qwen3_0p6b_sft/huggingface}
REWARD_FILE=${REWARD_FILE:-$(cd "$(dirname "$0")" && pwd)/step4_reward_gsm8k.py}

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files="$RL_DATA/train.parquet" \
  data.val_files="$RL_DATA/test.parquet" \
  data.train_batch_size=256 \
  data.max_prompt_length=512 \
  data.max_response_length=512 \
  data.filter_overlong_prompts=True \
  data.truncation='error' \
  actor_rollout_ref.model.path="$ACTOR_MODEL" \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=64 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0.001 \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
  custom_reward_function.path="$REWARD_FILE" \
  custom_reward_function.name=compute_score \
  algorithm.kl_ctrl.kl_coef=0.001 \
  trainer.logger='["console"]' \
  trainer.project_name=qwen3-gsm8k-grpo \
  trainer.experiment_name=qwen3-0p6b-grpo \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.save_freq=50 \
  trainer.test_freq=10 \
  trainer.total_epochs=2 "$@"
