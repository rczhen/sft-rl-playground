# Qwen3-0.6B 后训练完整示例：Qwen3-4B 标注 SFT → verl GRPO(RLVR)

一条端到端的 pipeline，演示我们前面聊过的标准配方:
**用强模型蒸馏 + 拒绝采样做高质量 SFT 冷启动 → 在可验证奖励上做 RL 提纯。**

- **Task**: GSM8K（小学数学应用题）。选它是因为答案天然可验证（抽出最终数字与 gold 比对），
  非常适合 RLVR——RL 阶段不需要任何人工标注，奖励完全由规则函数给出。
- **教师**: `Qwen/Qwen3-4B`，负责为训练题生成带思维链的解答。
- **学生**: `Qwen/Qwen3-0.6B`，先 SFT 学会格式与基本解题，再用 GRPO 提升正确率。

> ⚠️ 说明：这套脚本是对照 verl 当前官方文档（v0.7 / latest）组装的可运行脚手架，
> 但**未在本环境实跑过 GPU 训练**（沙箱无 GPU、无法下载权重）。请在你的 GPU 机器上按下方步骤验证。
> 不同 verl 版本的个别配置键可能略有出入，跑前用 `--help` 或查 `verl/trainer/config` 核对。

---

## 文件结构

```
qwen3_gsm8k_pipeline/
├── step1_annotate_sft_data.py   # Qwen3-4B 拒绝采样标注 → SFT parquet(messages 格式)
├── step2_run_sft.sh             # verl FSDP SFT Trainer 微调 Qwen3-0.6B
├── step3_prepare_rl_data.py     # 生成 RL parquet(含 reward_model.ground_truth)
├── step4_reward_gsm8k.py        # 自定义可验证奖励函数(RLVR 核心)
└── step5_run_grpo.sh            # verl main_ppo 跑 GRPO，actor 指向 SFT 权重
```

## 环境准备

```bash
# 1) 装 verl（推荐用其官方 docker；下面是源码安装）
git clone https://github.com/volcengine/verl.git
cd verl && pip install -e .

# 2) 关键依赖：Qwen3 需要 transformers>=4.51；RL/标注用 vLLM
pip install "transformers>=4.51.0" vllm datasets pandas pyarrow

# 显存参考（bf16）：
#   - Qwen3-4B 推理标注：单卡 ~16GB 起
#   - Qwen3-0.6B SFT：    单卡 ~16GB 足够
#   - Qwen3-0.6B GRPO：   单卡 24GB 可跑（actor + vLLM rollout + ref 同卡）
```

## 运行顺序

```bash
# ── 阶段一：SFT ────────────────────────────────────────────
# Step 1: 用 Qwen3-4B 标注（拒绝采样只留答对的），产出 ~/data/gsm8k_sft/{train,val}.parquet
python step1_annotate_sft_data.py --teacher Qwen/Qwen3-4B --num_train 4000 --k 4

# Step 2: 用 verl SFT Trainer 微调 Qwen3-0.6B，产出到 ~/ckpts/qwen3_0p6b_sft
bash step2_run_sft.sh

# Step 2.5: 把 SFT 的分片 checkpoint 合并成 HF 格式，供 RL 的 actor 加载
#   verl 提供 model merger；典型用法（请按你的版本核对子命令/参数）：
python -m verl.model_merger merge \
  --backend fsdp \
  --local_dir ~/ckpts/qwen3_0p6b_sft/global_step_<N>/actor \
  --target_dir ~/ckpts/qwen3_0p6b_sft/huggingface
#   （部分新版 SFT Trainer 会直接在保存目录下生成 huggingface/ 子目录，则可跳过此步）

# ── 阶段二：RL(GRPO / RLVR) ───────────────────────────────
# Step 3: 生成 RL 数据，产出 ~/data/gsm8k_rl/{train,test}.parquet
python step3_prepare_rl_data.py

# Step 4: 先本地自测一下奖励函数没问题
python step4_reward_gsm8k.py     # 打印 "reward self-test passed"

# Step 5: 在 SFT 后的模型上跑 GRPO
ACTOR_MODEL=~/ckpts/qwen3_0p6b_sft/huggingface bash step5_run_grpo.sh
```

## 关键设计点（也是面试常被追问的地方）

1. **为什么 SFT 要拒绝采样、只留答对的？** SFT 是模仿学习，天花板由示范质量决定；
   喂错误示范会教坏学生、放大幻觉。只保留校验通过的解答 = 自动质控。

2. **SFT 与 RL 的输入分布必须对齐。** 三个脚本共用同一段 `INSTRUCTION` 包装和
   `#### <number>` 输出格式，否则学生在 RL 阶段会面对它没见过的提示分布，冷启动优势打折。

3. **GRPO 为什么不配 critic？** GRPO 用「同一 prompt 采 n 条、组内相对比较」来估计优势，
   省掉了 PPO 里的价值模型——所以 `step5` 里没有 `critic.*`，但必须设 `rollout.n>1`（这里=8）。

4. **奖励函数就是 RLVR 的灵魂。** `step4` 是个确定性规则（抽答案 + 数值比对），
   不是学出来的 reward model，因此几乎无法 reward hacking、零标注成本——这正是 RLVR 爆火的核心原因。

5. **能不能跳过 SFT 直接 RL？** 可以试（把 `ACTOR_MODEL` 设回 `Qwen/Qwen3-0.6B`），
   但 0.6B 在 GSM8K 上初始正确率偏低，可能遇到冷启动问题（奖励长期接近 0、学不动）。
   先 SFT 把 pass@k 抬到非零，再 RL，是更稳的路径。

## 可调旋钮

| 目标 | 调什么 |
|---|---|
| 标注更快/更省 | `step1` 调小 `--num_train`、`--k` |
| SFT 欠拟合 | `step2` 加 `trainer.total_epochs`、调 `optim.lr` |
| RL 想要纯二元奖励 | `step4` 把 `return 0.1` 改成 `return 0.0` |
| RL 探索不足 | `step5` 调大 `rollout.n` 或 `actor.entropy_coeff` |
| RL 偏离原模型太远 | `step5` 调大 `kl_loss_coef` |
| 显存不够 | 调小 `*_micro_batch_size_per_gpu`、`gpu_memory_utilization`，开 `enable_gradient_checkpointing` |
