"""
Reward utilities for Weird AI.

This module connects Chapter 6 of Build a Reasoning Model from Scratch to the
Weird AI project.

The book uses RLVR: reinforcement learning with verifiable rewards.

For math:
    generated answer -> deterministic verifier -> reward 0 or 1

For Weird AI:
    generated lyrics -> project evaluator -> heuristic reward between 0 and 1

This file does not train the model yet. Instead, it prepares the reward and
group-relative advantage data that a future GRPO-style training loop would need.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean, pstdev
from typing import Callable, Iterable, Optional


EvaluationFunction = Callable[[str], dict]


@dataclass
class RolloutReward:
    """
    Store reward information for one generated rollout.

    Attributes:
        prompt: The original prompt.
        text: The generated lyrics.
        evaluation: Full evaluation dictionary for the rollout.
        reward: Normalized reward value.
        advantage: Group-relative advantage.
        index: Rollout number, starting at 1.
    """

    prompt: str
    text: str
    evaluation: dict
    reward: float
    advantage: float
    index: int


def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    """
    Clamp a value to a numeric range.

    Args:
        value: Numeric value to clamp.
        minimum: Lowest allowed value.
        maximum: Highest allowed value.

    Returns:
        The clamped value.
    """
    if value < minimum:
        return minimum
    if value > maximum:
        return maximum
    return value


def extract_score(evaluation: dict, score_key: str = "overall_score") -> float:
    """
    Extract a numeric score from an evaluation dictionary.

    Args:
        evaluation: Evaluation dictionary, usually from weird_ai.evaluate.
        score_key: Key containing the main score.

    Returns:
        Score as a float. Missing or invalid values become 0.0.
    """
    try:
        return float(evaluation[score_key])
    except (KeyError, TypeError, ValueError):
        return 0.0


def normalize_reward(
    score: float,
    *,
    minimum: float = 0.0,
    maximum: float = 1.0,
) -> float:
    """
    Normalize a score into the 0.0 to 1.0 reward range.

    Args:
        score: Raw score.
        minimum: Expected minimum score.
        maximum: Expected maximum score.

    Returns:
        Normalized reward in the range [0.0, 1.0].
    """
    if maximum == minimum:
        return 0.0
    
    normalized = (score - minimum) / (maximum - minimum)
    return clamp(normalized, 0.0, 1.0)


def reward_from_evaluation(
    evaluation: dict,
    *,
    score_key: str = "overall_score",
    minimum: float = 0.0,
    maximum: float = 1.0,
) -> float:
    """
    Convert an evaluation dictionary into a reward.

    Args:
        evaluation: Evaluation dictionary.
        score_key: Key containing the main score.
        minimum: Expected minimum score.
        maximum: Expected maximum score.

    Returns:
        Normalized reward.
    """
    score = extract_score(evaluation, score_key)
    return normalize_reward(score, minimum=minimum, maximum=maximum)


def compute_group_advantages(
    rewards: Iterable[float],
    *,
    normalize: bool = False,
    epsilon: float = 1e-8,
) -> list[float]:
    """
    Compute group-relative advantages.

    In GRPO-style training, each rollout is compared with the other rollouts
    generated for the same prompt.

    Basic advantage:
        advantage = reward - mean(group_rewards)

    Optional normalized advantage:
        advantage = (reward - mean(group_rewards)) / std(group_rewards)

    Args:
        rewards: Reward values for a group of rollouts.
        normalize: Whether to divide by group standard deviation.
        epsilon: Small value to avoid division by zero.

    Returns:
        List of advantages in the same order as rewards.
    """
    reward_list = list(rewards)
    if not reward_list:
        return []

    group_mean = mean(reward_list)
    advantages = [r - group_mean for r in reward_list]

    if normalize:
        std_dev = pstdev(reward_list)
        advantages = [adv / (std_dev + epsilon) for adv in advantages]

    return advantages


def build_rollout_reward(
    prompt: str,
    text: str,
    evaluation: dict,
    reward: float,
    advantage: float,
    index: int,
) -> RolloutReward:
    """
    Build a RolloutReward object.

    Args:
        prompt: Original prompt.
        text: Generated lyrics.
        evaluation: Evaluation dictionary.
        reward: Reward value.
        advantage: Group-relative advantage.
        index: Rollout number.

    Returns:
        RolloutReward instance.
    """
    return RolloutReward(
        prompt=prompt,
        text=text,
        evaluation=evaluation,
        reward=reward,
        advantage=advantage,
        index=index,
    )


def prepare_reward_batch(
    prompt: str,
    rollouts: list[str],
    evaluation_func: EvaluationFunction,
    *,
    score_key: str = "overall_score",
    reward_minimum: float = 0.0,
    reward_maximum: float = 1.0,
    normalize_advantages: bool = False,
) -> list[RolloutReward]:
    """
    Evaluate rollouts, compute rewards, and compute group-relative advantages.

    This is the main assignment function. It prepares the information a future
    GRPO-style training loop would need.

    Args:
        prompt: Original prompt.
        rollouts: Generated lyric candidates for the same prompt.
        evaluation_func: Function that evaluates one rollout.
        score_key: Key containing the main score in the evaluation dictionary.
        reward_minimum: Expected minimum evaluation score.
        reward_maximum: Expected maximum evaluation score.
        normalize_advantages: Whether to standardize advantages.

    Returns:
        List of RolloutReward objects.
    """
    if not rollouts:
        return []

    evaluations = [evaluation_func(text) for text in rollouts]
    rewards = [
        reward_from_evaluation(
            eval_dict,
            score_key=score_key,
            minimum=reward_minimum,
            maximum=reward_maximum,
        )
        for eval_dict in evaluations
    ]
    advantages = compute_group_advantages(rewards, normalize=normalize_advantages)

    batch = []
    for i, (text, eval_dict, reward, adv) in enumerate(zip(rollouts, evaluations, rewards, advantages), start=1):
        batch.append(
            build_rollout_reward(
                prompt=prompt,
                text=text,
                evaluation=eval_dict,
                reward=reward,
                advantage=adv,
                index=i,
            )
        )

    return batch


def rank_by_reward(batch: list[RolloutReward], *, descending: bool = True) -> list[RolloutReward]:
    """
    Sort rollout records by reward.

    Args:
        batch: RolloutReward objects.
        descending: If True, highest reward first.

    Returns:
        Sorted RolloutReward list.
    """
    return sorted(batch, key=lambda x: x.reward, reverse=descending)


def get_best_rollout(batch: list[RolloutReward]) -> Optional[RolloutReward]:
    """
    Return the highest-reward rollout.

    Args:
        batch: RolloutReward objects.

    Returns:
        Best rollout, or None if batch is empty.
    """
    if not batch:
        return None
    return max(batch, key=lambda x: x.reward)


def get_worst_rollout(batch: list[RolloutReward]) -> Optional[RolloutReward]:
    """
    Return the lowest-reward rollout.

    Args:
        batch: RolloutReward objects.

    Returns:
        Worst rollout, or None if batch is empty.
    """
    if not batch:
        return None
    return min(batch, key=lambda x: x.reward)


def summarize_reward_batch(batch: list[RolloutReward]) -> str:
    """
    Create a readable summary of a reward batch.

    Args:
        batch: RolloutReward objects.

    Returns:
        Multi-line summary string.
    """
    if not batch:
        return "No rollouts in batch."

    num_rollouts = len(batch)
    avg_reward = mean([r.reward for r in batch])
    best = get_best_rollout(batch)
    worst = get_worst_rollout(batch)

    lines = [
        f"Batch Summary ({num_rollouts} rollouts):",
        f"  Average Reward: {avg_reward:.4f}",
        f"  Best Rollout (Index {best.index}): Reward = {best.reward:.4f}",
        f"  Worst Rollout (Index {worst.index}): Reward = {worst.reward:.4f}",
        "  Rollout Details:"
    ]

    for item in batch:
        lines.append(f"    - Rollout {item.index}: Reward = {item.reward:.4f}, Advantage = {item.advantage:.4f}")

    return "\n".join(lines)