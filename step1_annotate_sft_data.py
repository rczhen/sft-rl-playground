#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 1 / 用 Qwen3-4B 作为"教师"为 GSM8K 标注 SFT 数据（拒绝采样 rejection sampling）

思路：
  1. 对每道训练题，让 Qwen3-4B 采样 k 条带思维链(CoT)的解答；
  2. 用 gold answer 校验每条解答的最终答案，只保留"答对"的；
  3. 把 (问题, 正确解答) 组装成对话格式(messages)，写成 verl SFT 所需的 parquet。

这一步本质就是 distillation + STaR 式拒绝采样，给 0.6B 学生模型做高质量 SFT 冷启动。
之所以"只保留答对的"，是因为 SFT 的天花板受示范数据质量限制——喂错的示范会教坏学生。

依赖: vllm, datasets, transformers>=4.51, pandas, pyarrow
运行: python step1_annotate_sft_data.py --teacher Qwen/Qwen3-4B --num_train 4000
"""
import argparse
import os
import re
import random
from collections import defaultdict

import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

# 教师/学生/RL 三处共用同一套指令包装，保证 SFT 与后续 RL 的输入分布一致。
# 注意：若改这里，请同步改 step3_prepare_rl_data.py 里的 INSTRUCTION。
INSTRUCTION = (
    "Solve the following grade-school math problem step by step. "
    "Show your reasoning briefly, then give the final answer on its own line "
    'in EXACTLY this format: "#### <number>".'
)

ANS_RE = re.compile(r"####\s*([-+]?[\d,]+(?:\.\d+)?)")


def build_teacher_prompt(tokenizer, question: str) -> str:
    messages = [
        {"role": "system", "content": "You are a careful math tutor."},
        {"role": "user", "content": f"{INSTRUCTION}\n\nProblem: {question}"},
    ]
    # Qwen3 是混合推理模型；这里关掉 thinking，让示范干净、简短，便于 0.6B 学生模仿。
    # 想保留更强推理可设 enable_thinking=True，但需在抽答案前剥掉 <think>...</think>。
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def extract_answer(text: str):
    m = ANS_RE.search(text)
    return m.group(1).replace(",", "").strip() if m else None


def gold_answer(answer_field: str):
    # GSM8K 的 answer 字段形如 "...#### 42"
    return extract_answer(answer_field)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="Qwen/Qwen3-4B")
    ap.add_argument("--out_dir", default=os.path.expanduser("~/data/gsm8k_sft"))
    ap.add_argument("--num_train", type=int, default=4000, help="用多少道训练题来标注")
    ap.add_argument("--k", type=int, default=4, help="每题采样多少条解答")
    ap.add_argument("--max_keep", type=int, default=2, help="每题最多保留多少条正确解答")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--val_size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.teacher, trust_remote_code=True)

    ds = load_dataset("openai/gsm8k", "main", split="train")
    if args.num_train > 0:
        ds = ds.select(range(min(args.num_train, len(ds))))

    questions = [r["question"] for r in ds]
    golds = [gold_answer(r["answer"]) for r in ds]
    prompts = [build_teacher_prompt(tokenizer, q) for q in questions]

    # 用 vLLM 批量生成，比 transformers .generate 快很多
    llm = LLM(
        model=args.teacher,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        max_model_len=2048,
    )
    sp = SamplingParams(
        n=args.k, temperature=args.temperature, top_p=0.95, max_tokens=args.max_tokens
    )
    outputs = llm.generate(prompts, sp)

    rows = []
    kept_per_q = defaultdict(int)
    n_correct = 0
    for i, out in enumerate(outputs):
        gold = golds[i]
        if gold is None:
            continue
        seen = set()  # 同题相同解答去重
        for cand in out.outputs:
            sol = cand.text.strip()
            pred = extract_answer(sol)
            if pred is None or pred != gold:
                continue  # 拒绝：答错或没按格式给答案
            if sol in seen:
                continue
            seen.add(sol)
            if kept_per_q[i] >= args.max_keep:
                break
            kept_per_q[i] += 1
            n_correct += 1
            # SFT 训练样本：user 指令 + assistant 正确解答（不带 system，和 RL prompt 对齐）
            rows.append({
                "messages": [
                    {"role": "user", "content": f"{INSTRUCTION}\n\nProblem: {questions[i]}"},
                    {"role": "assistant", "content": sol},
                ]
            })

    random.shuffle(rows)
    val = rows[: args.val_size]
    train = rows[args.val_size:]

    train_path = os.path.join(args.out_dir, "train.parquet")
    val_path = os.path.join(args.out_dir, "val.parquet")
    pd.DataFrame(train).to_parquet(train_path)
    pd.DataFrame(val).to_parquet(val_path)

    solved = sum(1 for v in kept_per_q.values() if v > 0)
    print(f"[done] 标注完成：{len(questions)} 道题中 {solved} 道至少有一条正确解答")
    print(f"       共保留正确示范 {n_correct} 条")
    print(f"       train: {len(train)} -> {train_path}")
    print(f"       val:   {len(val)} -> {val_path}")


if __name__ == "__main__":
    main()
