"""
Reward diagnostics utilities for Weird AI.

Chapter 7 focuses on improving GRPO by tracking training metrics, detecting
instability, preventing reward exploitation, and adding format rewards.

This module does not train a model. It gives students tools to inspect whether
the reward signal from Weird AI is healthy enough to use in future training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean, pstdev
from typing import Iterable, Optional


@dataclass
class DiagnosticWarning:
    """A warning produced by reward diagnostics."""

    code: str
    message: str
    severity: str = "warning"
    details: dict = field(default_factory=dict)


@dataclass
class DiagnosticReport:
    """Summary of reward and output diagnostics."""

    reward_count: int
    reward_average: float
    reward_min: float
    reward_max: float
    reward_std: float
    advantage_average: float
    advantage_std: float
    warnings: list[DiagnosticWarning] = field(default_factory=list)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _normalize_word(token: str) -> str:
    return token.lower().strip(".,!?;:\"'`()[]{}<>/-")


def moving_average(values: Iterable[float], window_size: int = 3) -> list[float]:
    """
    Compute a simple moving average.

    Example:
        [1, 2, 3, 4] with window_size=2 -> [1.0, 1.5, 2.5, 3.5]
    """
    items = [float(v) for v in values]
    if window_size < 1:
        raise ValueError("window_size must be at least 1.")
    if not items:
        return []

    result: list[float] = []
    for i in range(len(items)):
        start = max(0, i - window_size + 1)
        window = items[start : i + 1]
        result.append(float(mean(window)))
    return result


def summarize_values(values: Iterable[float]) -> dict:
    """
    Compute count, average, min, max, and population standard deviation.

    Empty input should return count=0 and zeros for the numeric fields.
    """
    items = [float(v) for v in values]
    if not items:
        return {
            "count": 0,
            "average": 0.0,
            "min": 0.0,
            "max": 0.0,
            "std": 0.0,
        }

    return {
        "count": len(items),
        "average": float(mean(items)),
        "min": float(min(items)),
        "max": float(max(items)),
        "std": float(pstdev(items)),
    }


def advantage_statistics(advantages: Iterable[float]) -> dict:
    """Summarize advantage average and standard deviation."""
    summary = summarize_values(advantages)
    return {
        "count": summary["count"],
        "average": summary["average"],
        "min": summary["min"],
        "max": summary["max"],
        "std": summary["std"],
    }


def detect_reward_collapse(
    rewards: Iterable[float],
    *,
    min_std: float = 0.01,
) -> Optional[DiagnosticWarning]:
    """
    Detect whether rewards have collapsed to nearly identical values.

    Reward collapse matters because GRPO-style learning depends on differences
    within a group. If all rewards are identical, the advantage signal disappears.
    """
    items = [float(r) for r in rewards]
    if len(items) < 2:
        return None

    reward_std = float(pstdev(items))
    if reward_std < min_std:
        return DiagnosticWarning(
            code="reward_collapse",
            message=f"Reward standard deviation ({reward_std:.4f}) is below threshold ({min_std:.4f}).",
            severity="warning",
            details={
                "std": reward_std,
                "min_std": min_std,
                "count": len(items),
            },
        )
    return None


def get_nonempty_lines(text: str) -> list[str]:
    """Return stripped non-empty lines."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def repeated_line_ratio(text: str) -> float:
    """
    Compute the fraction of non-empty lines that are repeated beyond first use.
    """
    lines = [" ".join(line.lower().split()) for line in get_nonempty_lines(text)]
    if not lines:
        return 0.0

    seen: set[str] = set()
    repeated = 0
    for line in lines:
        if line in seen:
            repeated += 1
        else:
            seen.add(line)
    return float(repeated / len(lines))


def repeated_word_ratio(text: str) -> float:
    """
    Compute the fraction of words that are repeated beyond first use.

    This is a simple heuristic. Lowercase words and strip basic punctuation.
    """
    words = [
        normalized
        for raw in text.split()
        if (normalized := _normalize_word(raw))
    ]
    if not words:
        return 0.0

    seen: set[str] = set()
    repeated = 0
    for word in words:
        if word in seen:
            repeated += 1
        else:
            seen.add(word)
    return float(repeated / len(words))


def detect_short_high_reward(
    text: str,
    reward: float,
    *,
    min_lines: int = 4,
    high_reward: float = 0.85,
) -> Optional[DiagnosticWarning]:
    """Detect suspiciously short outputs with high reward."""
    line_count = len(get_nonempty_lines(text))
    if float(reward) >= high_reward and line_count < min_lines:
        return DiagnosticWarning(
            code="short_high_reward",
            message=(
                f"Output has high reward ({float(reward):.2f} >= {high_reward:.2f}) "
                f"with only {line_count} non-empty lines (< {min_lines})."
            ),
            severity="warning",
            details={
                "line_count": line_count,
                "min_lines": min_lines,
                "reward": float(reward),
                "high_reward": high_reward,
            },
        )
    return None


def detect_repetition_hacking(
    text: str,
    *,
    max_repeated_line_ratio: float = 0.25,
    max_repeated_word_ratio: float = 0.40,
) -> list[DiagnosticWarning]:
    """Detect possible repetition-based reward hacking."""
    line_ratio = repeated_line_ratio(text)
    word_ratio = repeated_word_ratio(text)
    warnings: list[DiagnosticWarning] = []

    if line_ratio > max_repeated_line_ratio:
        warnings.append(
            DiagnosticWarning(
                code="repeated_lines",
                message=(
                    f"Repeated line ratio ({line_ratio:.2f}) exceeds threshold "
                    f"({max_repeated_line_ratio:.2f})."
                ),
                severity="warning",
                details={
                    "repeated_line_ratio": line_ratio,
                    "threshold": max_repeated_line_ratio,
                },
            )
        )

    if word_ratio > max_repeated_word_ratio:
        warnings.append(
            DiagnosticWarning(
                code="repeated_words",
                message=(
                    f"Repeated word ratio ({word_ratio:.2f}) exceeds threshold "
                    f"({max_repeated_word_ratio:.2f})."
                ),
                severity="warning",
                details={
                    "repeated_word_ratio": word_ratio,
                    "threshold": max_repeated_word_ratio,
                },
            )
        )

    return warnings


def format_reward(
    text: str,
    *,
    target_line_count: int = 8,
    line_tolerance: int = 2,
    min_line_length: int = 5,
    max_line_length: int = 100,
    explanation_markers: Optional[list[str]] = None,
) -> float:
    """
    Compute a simple format reward for lyric output.

    Suggested scoring:
- 0.25 for non-empty output
- 0.25 for line count within tolerance
- 0.25 for most lines within length bounds
- 0.25 for no explanation markers
    """
    lines = get_nonempty_lines(text)
    if not lines:
        return 0.0

    score = 0.25

    if abs(len(lines) - target_line_count) <= line_tolerance:
        score += 0.25

    in_bounds = sum(
        1 for line in lines if min_line_length <= len(line) <= max_line_length
    )
    if (in_bounds / len(lines)) >= 0.5:
        score += 0.25

    markers = (
        explanation_markers
        if explanation_markers is not None
        else ["here are", "explanation:", "revised lyrics:"]
    )
    lowered = text.lower()
    if not any(marker.lower() in lowered for marker in markers):
        score += 0.25

    return float(_clamp(score, 0.0, 1.0))


def combine_rewards(
    creative_reward: float,
    format_reward_value: float,
    *,
    creative_weight: float = 0.75,
    format_weight: float = 0.25,
) -> float:
    """Combine creative reward and format reward as a weighted average."""
    if creative_weight < 0 or format_weight < 0:
        raise ValueError("Reward weights must be non-negative.")

    total_weight = creative_weight + format_weight
    if total_weight == 0:
        return 0.0

    weighted_avg = (
        float(creative_reward) * float(creative_weight)
        + float(format_reward_value) * float(format_weight)
    ) / float(total_weight)
    return float(_clamp(weighted_avg, 0.0, 1.0))


def diagnose_rollout(
    text: str,
    reward: float,
    *,
    min_lines: int = 4,
    high_reward: float = 0.85,
) -> list[DiagnosticWarning]:
    """Run output-level diagnostics for one generated rollout."""
    warnings: list[DiagnosticWarning] = []

    short_warning = detect_short_high_reward(
        text,
        reward,
        min_lines=min_lines,
        high_reward=high_reward,
    )
    if short_warning is not None:
        warnings.append(short_warning)

    warnings.extend(detect_repetition_hacking(text))
    return warnings


def build_diagnostic_report(
    rewards: Iterable[float],
    advantages: Iterable[float],
    texts: Optional[list[str]] = None,
) -> DiagnosticReport:
    """Build a diagnostic report for rewards, advantages, and optional rollout texts."""
    reward_list = [float(r) for r in rewards]
    advantage_list = [float(a) for a in advantages]

    reward_stats = summarize_values(reward_list)
    adv_stats = advantage_statistics(advantage_list)

    warnings: list[DiagnosticWarning] = []
    collapse_warning = detect_reward_collapse(reward_list)
    if collapse_warning is not None:
        warnings.append(collapse_warning)

    if texts is not None:
        for text, reward in zip(texts, reward_list):
            warnings.extend(diagnose_rollout(text, reward))

    return DiagnosticReport(
        reward_count=reward_stats["count"],
        reward_average=reward_stats["average"],
        reward_min=reward_stats["min"],
        reward_max=reward_stats["max"],
        reward_std=reward_stats["std"],
        advantage_average=adv_stats["average"],
        advantage_std=adv_stats["std"],
        warnings=warnings,
    )


def summarize_diagnostic_report(report: DiagnosticReport) -> str:
    """Convert a DiagnosticReport into readable text."""
    lines = [
        f"Rewards (n={report.reward_count}): avg={report.reward_average:.4f}, "
        f"min={report.reward_min:.4f}, max={report.reward_max:.4f}, std={report.reward_std:.4f}",
        f"Advantages: avg={report.advantage_average:.4f}, std={report.advantage_std:.4f}",
    ]

    if not report.warnings:
        lines.append("Warnings: No warnings (all diagnostics healthy).")
    else:
        lines.append(f"Warnings ({len(report.warnings)}):")
        for idx, warning in enumerate(report.warnings, start=1):
            lines.append(
                f"  {idx}. [{warning.severity.upper()}] {warning.code}: {warning.message}"
            )

    return "\n".join(lines)