#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 3 / 准备 verl RL(GRPO) 训练所需的 parquet

每条样本必须包含 verl 计算奖励所需字段：
  - data_source            : 数据集名（reward 路由用）
  - prompt                 : 对话格式的输入（list[{role, content}]），verl 会套 chat_template
  - reward_model.ground_truth : gold 答案（reward 函数据此判分）
  - extra_info             : 附加信息（可选，会原样传给 reward 函数）

prompt 用与 SFT 完全一致的指令包装，确保学生在 RL 阶段看到的输入分布与 SFT 对齐。

依赖: datasets, pandas, pyarrow
运行: python step3_prepare_rl_data.py
"""
import argparse
import os
import re

import pandas as pd
from datasets import load_dataset

# 必须与 step1 / step4 中的格式约定保持一致
INSTRUCTION = (
    "Solve the following grade-school math problem step by step. "
    "Show your reasoning briefly, then give the final answer on its own line "
    'in EXACTLY this format: "#### <number>".'
)
ANS_RE = re.compile(r"####\s*([-+]?[\d,]+(?:\.\d+)?)")


def gold_answer(answer_field: str):
    m = ANS_RE.search(answer_field)
    return m.group(1).replace(",", "").strip() if m else None


def to_row(example, idx, split):
    q = example["question"]
    gt = gold_answer(example["answer"])
    return {
        "data_source": "openai/gsm8k",
        "prompt": [{"role": "user", "content": f"{INSTRUCTION}\n\nProblem: {q}"}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": gt},
        "extra_info": {"split": split, "index": idx, "question": q, "answer": gt},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.expanduser("~/data/gsm8k_rl"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    train = load_dataset("openai/gsm8k", "main", split="train")
    test = load_dataset("openai/gsm8k", "main", split="test")

    train_rows = [to_row(e, i, "train") for i, e in enumerate(train)]
    test_rows = [to_row(e, i, "test") for i, e in enumerate(test)]

    train_path = os.path.join(args.out_dir, "train.parquet")
    test_path = os.path.join(args.out_dir, "test.parquet")
    pd.DataFrame(train_rows).to_parquet(train_path)
    pd.DataFrame(test_rows).to_parquet(test_path)
    print(f"[done] train={len(train_rows)} -> {train_path}")
    print(f"       test ={len(test_rows)} -> {test_path}")


if __name__ == "__main__":
    main()
