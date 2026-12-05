"""确定性 prompt lookup 草稿 + 精确投机采样；无需第二份模型权重。

对确定性候选 c，草稿分布 q 是 c 处的点质量。
按 p(c) 接受；拒绝后在除 c 以外的目标概率上重采样。
这样接受与拒绝两部分相加仍是目标分布 p（浮点精度范围内）。
自定义 proposer 也必须是确定性的；不接受缺少 q 概率的随机草稿器。
"""

import torch


def prompt_lookup(history: tuple[int, ...], limit: int, max_ngram: int = 8) -> tuple[int, ...]:
    if limit <= 0:
        return ()
    n = len(history)
    for width in range(min(max_ngram, n - 1), 0, -1):
        suffix = history[-width:]
        for start in range(n - width - 1, -1, -1):
            if history[start:start + width] == suffix:
                return history[start + width:min(n, start + width + limit)]
    return ()


def categorical(weights: torch.Tensor) -> torch.Tensor:
    # 与原 Sampler 同样使用指数竞争；不需要 .item() 或 CPU 同步。
    noise = torch.empty_like(weights).exponential_().clamp_min_(1e-10)
    return (weights / noise).argmax(dim=-1)


def sample_verified(logits: torch.Tensor, temperature: float, proposal: tuple[int, ...]):
    """返回定长 token 缓冲区、有效 token 个数（GPU 标量）。"""
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    count = len(proposal)
    if count == 0:
        return categorical(probs), torch.ones((), device=logits.device, dtype=torch.int64)
    candidates = torch.tensor(proposal, device=logits.device, dtype=torch.int64)
    positions = torch.arange(count, device=logits.device)
    accept = torch.rand(count, device=logits.device) < probs[positions, candidates]
    accepted = accept.to(torch.int64).cumprod(0).sum()
    residual = probs.clone()
    residual[positions, candidates] = 0
    # p(c)=1 时该残差行可能全零，但这行不可能成为拒绝位置，结果不会被使用。
    sampled = categorical(residual)
    sampled[:count] = torch.where(positions < accepted, candidates, sampled[:count])
    return sampled, accepted + 1

