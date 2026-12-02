"""
Mini-GRPO utilities for Weird AI.

This advanced lesson adds the missing reinforcement learning step to the course.
It is educational, not production GRPO. It omits KL penalties, clipped ratios,
reference models, checkpointing, and distributed rollout collection.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Iterable, Optional, Protocol
import torch
import torch.nn.functional as F

GenerationFunction = Callable[..., str]
EvaluationFunction = Callable[[str], dict]

class PolicyModelLike(Protocol):
    def parameters(self): ...

@dataclass
class Rollout:
    prompt: str
    text: str
    evaluation: dict
    reward: float
    advantage: float
    logprob: float
    index: int

@dataclass
class MiniGRPOResult:
    prompt: str
    rollouts: list[Rollout]
    loss: float
    reward_average: float
    advantage_average: float
    optimizer_step_completed: bool
    metadata: dict[str, Any] = field(default_factory=dict)

def extract_reward(evaluation: dict, score_key: str = "overall_score") -> float:
    """Extract a reward from an evaluation dictionary. Missing/invalid rewards become 0.0."""
    if not isinstance(evaluation, dict) or score_key not in evaluation:
        return 0.0
    raw = evaluation[score_key]
    if raw is None or isinstance(raw, bool):
        return 0.0
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if math.isnan(value) or math.isinf(value) else value

def compute_group_advantages(rewards: Iterable[float], *, normalize: bool=False, epsilon: float=1e-8) -> list[float]:
    """Compute group-relative advantages: reward - mean(rewards)."""
    reward_list = [float(r) for r in rewards]
    if not reward_list:
        return []
    mean_reward = sum(reward_list) / len(reward_list)
    advantages = [r - mean_reward for r in reward_list]
    if normalize:
        variance = sum(a * a for a in advantages) / len(advantages)
        std = math.sqrt(variance) + epsilon
        advantages = [a / std for a in advantages]
    return advantages

def generate_rollouts(prompt: str, generation_func: GenerationFunction, *, num_rollouts: int=4,
                      temperature: float=1.0, top_p: Optional[float]=None, max_new_tokens: int=120,
                      **kwargs: Any) -> list[str]:
    """Generate multiple rollouts from the same prompt."""
    if num_rollouts < 1:
        raise ValueError("num_rollouts must be >= 1")
    rollouts: list[str] = []
    for _ in range(num_rollouts):
        text = generation_func(
            prompt,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            **kwargs,
        )
        rollouts.append(text)
    return rollouts

def evaluate_rollouts(texts: list[str], evaluation_func: EvaluationFunction, *, score_key: str="overall_score") -> tuple[list[dict], list[float]]:
    """Evaluate rollout texts and extract rewards."""
    evaluations: list[dict] = []
    rewards: list[float] = []
    for text in texts:
        eval_result = evaluation_func(text)
        evaluations.append(eval_result)
        rewards.append(extract_reward(eval_result, score_key=score_key))
    return evaluations, rewards

def sequence_logprob_from_token_logprobs(token_logprobs: torch.Tensor, *, reduction: str="mean") -> torch.Tensor:
    """Convert token log probabilities into a scalar sequence log probability."""
    if reduction == "sum":
        return token_logprobs.sum()
    if reduction == "mean":
        if token_logprobs.numel() == 0:
            return torch.tensor(0.0, dtype=token_logprobs.dtype, device=token_logprobs.device)
        return token_logprobs.mean()
    raise ValueError(f"Unsupported reduction: {reduction!r}. Expected 'sum' or 'mean'.")

def selected_token_logprobs(logits: torch.Tensor, target_token_ids: torch.Tensor) -> torch.Tensor:
    """Compute log probabilities of selected target tokens."""
    if logits.ndim < 1 or target_token_ids.shape != logits.shape[:-1]:
        raise ValueError(
            f"Shape mismatch: target_token_ids shape {tuple(target_token_ids.shape)} "
            f"must match logits leading shape {tuple(logits.shape[:-1])}"
        )
    log_probs = F.log_softmax(logits, dim=-1)
    gathered = log_probs.gather(
        dim=-1,
        index=target_token_ids.to(device=logits.device, dtype=torch.long).unsqueeze(-1),
    )
    return gathered.squeeze(-1)

def compute_policy_gradient_loss(logprobs: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
    """Compute educational policy-gradient loss: -(advantages * logprobs).mean()."""
    if logprobs.shape != advantages.shape:
        raise ValueError(
            f"Shape mismatch: logprobs shape {tuple(logprobs.shape)} "
            f"must match advantages shape {tuple(advantages.shape)}"
        )
    adv_tensor = advantages.to(device=logprobs.device, dtype=logprobs.dtype)
    return -(adv_tensor * logprobs).mean()

def compute_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Compute average entropy from logits."""
    probs = F.softmax(logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    return -(probs * log_probs).sum(dim=-1).mean()

def build_rollout_records(prompt: str, texts: list[str], evaluations: list[dict], rewards: list[float], advantages: list[float], logprobs: list[float]) -> list[Rollout]:
    """Package rollout information into Rollout dataclasses."""
    expected_len = len(texts)
    if not (
        len(evaluations) == expected_len
        and len(rewards) == expected_len
        and len(advantages) == expected_len
        and len(logprobs) == expected_len
    ):
        raise ValueError("All rollout input sequences must have the same length.")

    records: list[Rollout] = []
    for idx, (text, evaluation, reward, advantage, logprob) in enumerate(
        zip(texts, evaluations, rewards, advantages, logprobs), start=1
    ):
        records.append(
            Rollout(
                prompt=prompt,
                text=text,
                evaluation=evaluation,
                reward=float(reward),
                advantage=float(advantage),
                logprob=float(logprob),
                index=idx,
            )
        )
    return records

def mini_grpo_update(*, prompt: str, model: PolicyModelLike, optimizer: torch.optim.Optimizer,
                     generation_func: GenerationFunction, evaluation_func: EvaluationFunction,
                     logprob_func: Callable[[str, str], torch.Tensor], num_rollouts: int=4,
                     score_key: str="overall_score", normalize_advantages: bool=False,
                     temperature: float=1.0, top_p: Optional[float]=None, max_new_tokens: int=120,
                     gradient_clip_norm: Optional[float]=None, **kwargs: Any) -> MiniGRPOResult:
    """Run one educational mini-GRPO update."""
    texts = generate_rollouts(
        prompt,
        generation_func,
        num_rollouts=num_rollouts,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        **kwargs,
    )
    evaluations, rewards = evaluate_rollouts(texts, evaluation_func, score_key=score_key)
    advantages = compute_group_advantages(rewards, normalize=normalize_advantages)

    rollout_logprob_tensors = [logprob_func(prompt, text) for text in texts]
    scalar_logprobs = torch.stack(
        [lp.mean() if lp.ndim > 0 else lp for lp in rollout_logprob_tensors]
    )
    advantage_tensor = torch.tensor(
        advantages, dtype=scalar_logprobs.dtype, device=scalar_logprobs.device
    )

    loss_tensor = compute_policy_gradient_loss(scalar_logprobs, advantage_tensor)

    optimizer.zero_grad()
    loss_tensor.backward()
    if gradient_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
    optimizer.step()

    logprob_floats = [float(lp.detach().item()) for lp in scalar_logprobs]
    rollouts = build_rollout_records(
        prompt=prompt,
        texts=texts,
        evaluations=evaluations,
        rewards=rewards,
        advantages=advantages,
        logprobs=logprob_floats,
    )

    reward_avg = sum(rewards) / len(rewards) if rewards else 0.0
    advantage_avg = sum(advantages) / len(advantages) if advantages else 0.0

    return MiniGRPOResult(
        prompt=prompt,
        rollouts=rollouts,
        loss=float(loss_tensor.detach().item()),
        reward_average=reward_avg,
        advantage_average=advantage_avg,
        optimizer_step_completed=True,
        metadata={
            "num_rollouts": num_rollouts,
            "score_key": score_key,
            "normalize_advantages": normalize_advantages,
            "temperature": temperature,
            "top_p": top_p,
            "max_new_tokens": max_new_tokens,
            "gradient_clip_norm": gradient_clip_norm,
        },
    )

def summarize_mini_grpo_result(result: MiniGRPOResult) -> str:
    """Create a readable summary of one mini-GRPO update."""
    lines = [
        f"Prompt: {result.prompt}",
        f"Loss: {result.loss:.4f} | Avg Reward: {result.reward_average:.4f} | Avg Advantage: {result.advantage_average:.4f}",
        f"Optimizer Step Completed: {result.optimizer_step_completed}",
        f"Rollouts ({len(result.rollouts)}):",
    ]
    for r in result.rollouts:
        lines.append(
            f"  [{r.index}] reward={r.reward:.4f}, adv={r.advantage:.4f}, logprob={r.logprob:.4f} | text={r.text!r}"
        )
    return "\n".join(lines)