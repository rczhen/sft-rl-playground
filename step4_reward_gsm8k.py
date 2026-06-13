#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 4 / verl 自定义奖励函数（可验证奖励 RLVR 的核心）

verl 的 RewardManager 会以固定签名调用本文件的 compute_score：
    compute_score(data_source, solution_str, ground_truth, extra_info=None)
其中：
  - solution_str : 模型生成的回答（已 detokenize，只含 response 部分）
  - ground_truth : RL 数据里 reward_model.ground_truth（即 gold 数字）

这就是 RLVR 与 RLHF 的根本区别：奖励不是来自一个学出来的 reward model，
而是来自一个确定性的、可验证的规则函数——这里就是"抽出最终答案并与 gold 比对"。
确定性规则几乎无法被 reward hacking，信号干净、零标注成本。

在 step5 的 run 脚本里用 custom_reward_function.path 指向本文件、
custom_reward_function.name=compute_score 即可启用。
"""
import re

ANS_RE = re.compile(r"####\s*([-+]?[\d,]+(?:\.\d+)?)")


def _extract(text: str):
    m = ANS_RE.search(text)
    return m.group(1).replace(",", "").strip() if m else None


def _to_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """奖励规则（沿用 verl GSM8K 约定）：
       答对 -> 1.0；按 "####" 格式给了答案但答错 -> 0.1；没给答案 -> 0.0。
       想要更纯粹的二元 RLVR 信号，可把最后一行 return 0.1 改成 return 0.0。"""
    pred = _extract(solution_str)
    if pred is None:
        return 0.0
    p, g = _to_float(pred), _to_float(ground_truth)
    if p is not None and g is not None and p == g:
        return 1.0
    return 0.1


if __name__ == "__main__":
    # 简单自测
    good = "We add 2 and 3 to get 5.\n#### 5"
    assert compute_score("openai/gsm8k", good, "5") == 1.0
    assert compute_score("openai/gsm8k", good, "6") == 0.1
    assert compute_score("openai/gsm8k", "no final answer here", "5") == 0.0
    print("reward self-test passed")
