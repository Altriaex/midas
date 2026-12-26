"""Compose one trajectory's chunk rewards from validated prefix scores."""

from math import isfinite

import numpy as np


REWARD_SYNTHESIS_ADDITIVE = "additive"
REWARD_SYNTHESIS_SHIFTED_PBRS = "shifted_pbrs"
REWARD_SYNTHESIS_PROGRESS_ONLY = "progress_only"
REWARD_SYNTHESIS_CHOICES = (
    REWARD_SYNTHESIS_ADDITIVE,
    REWARD_SYNTHESIS_SHIFTED_PBRS,
    REWARD_SYNTHESIS_PROGRESS_ONLY,
)
PROGRESS_ONLY_REWARD_FORMULA = "p_k - 1"
ADDITIVE_REWARD_FORMULA = "r_env + p_k"
SHIFTED_PBRS_REWARD_FORMULA = "-m_k + ((1 - p_{k-1}) - g * m_k * (1 - p_k))"
SHIFTED_PBRS_SCALED_REWARD_FORMULA = "-m_k + alpha * ((1 - p_{k-1}) - g * m_k * (1 - p_k))"
SHIFTED_PBRS_ALPHA = 1.0
SHIFTED_PBRS_INITIAL_PROGRESS = 0.0
SHIFTED_PBRS_ABSORBING_POTENTIAL = 0.0
SHIFTED_PBRS_TIMEOUT_MASK = 1.0


def uses_simulator_termination(synthesis: str) -> bool:
    """Return whether simulator success ends training episodes for a known mode."""
    if synthesis not in REWARD_SYNTHESIS_CHOICES:
        raise ValueError(f"Unknown reward synthesis mode: {synthesis}")
    return synthesis != REWARD_SYNTHESIS_PROGRESS_ONLY


def progress_only_reward_config_fields() -> dict:
    """Record the model-only reward and sampling contract for replay compatibility."""
    return {
        "formula": PROGRESS_ONLY_REWARD_FORMULA,
        "synthesis": REWARD_SYNTHESIS_PROGRESS_ONLY,
        "early_terminate_on_success": False,
        "mask_mode": "always_one",
        "success_buffer_allowed": False,
    }


def _validate_shaping_alpha(shaping_alpha: float) -> float:
    if type(shaping_alpha) not in (int, float) or not isfinite(shaping_alpha) or shaping_alpha <= 0.0:
        raise ValueError("shaping_alpha must be finite and > 0")
    return float(shaping_alpha)


def shifted_pbrs_reward_config_fields(
    discount: float, query_freq: int, shaping_alpha: float = SHIFTED_PBRS_ALPHA
) -> dict:
    """Record the shaping contract for a valid step discount, horizon and potential scale."""
    if type(discount) not in (int, float) or not 0.0 < discount <= 1.0 or not isfinite(discount):
        raise ValueError("discount must be finite and in (0, 1]")
    if type(query_freq) is not int or query_freq < 1:
        raise ValueError("query_freq must be a positive integer")
    alpha = _validate_shaping_alpha(shaping_alpha)
    formula = (
        SHIFTED_PBRS_REWARD_FORMULA
        if alpha == SHIFTED_PBRS_ALPHA
        else SHIFTED_PBRS_SCALED_REWARD_FORMULA
    )

    return {
        "formula": formula,
        "synthesis": REWARD_SYNTHESIS_SHIFTED_PBRS,
        "shaping_alpha": alpha,
        "discount": float(discount),
        "query_freq": query_freq,
        "block_discount": float(discount ** query_freq),
        "initial_progress": SHIFTED_PBRS_INITIAL_PROGRESS,
        "absorbing_potential": SHIFTED_PBRS_ABSORBING_POTENTIAL,
        "timeout_mask": SHIFTED_PBRS_TIMEOUT_MASK,
    }


def synthesize_chunk_rewards(
    base_rewards,
    masks,
    progress,
    *,
    synthesis=REWARD_SYNTHESIS_ADDITIVE,
    block_discount=None,
    shaping_alpha=SHIFTED_PBRS_ALPHA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return rewards, previous progress and shaping for one nonempty, aligned trajectory."""
    # Validate all three [block] vectors before combining scores with environment rewards.
    base_rewards = np.asarray(base_rewards, dtype=np.float64)
    masks = np.asarray(masks, dtype=np.float64)
    progress = np.asarray(progress, dtype=np.float64)
    if progress.ndim != 1 or progress.size == 0 or not (base_rewards.shape == masks.shape == progress.shape):
        raise ValueError("base_rewards, masks and progress must be equal-length, nonempty 1D arrays")
    if not all(np.all(np.isfinite(values)) for values in (base_rewards, masks, progress)):
        raise ValueError("base_rewards, masks and progress must be finite")
    if not np.all((0.0 <= progress) & (progress <= 1.0)):
        raise ValueError("progress must be in [0, 1]")
    if not np.all((masks == 0.0) | (masks == 1.0)):
        raise ValueError("masks must be binary")
    if synthesis not in REWARD_SYNTHESIS_CHOICES:
        raise ValueError(f"Unknown reward synthesis mode: {synthesis}")

    # Shift [block] scores by one, using a fixed reference instead of scoring the reset frame.
    prev_progress = np.empty_like(progress)
    prev_progress[0] = SHIFTED_PBRS_INITIAL_PROGRESS
    prev_progress[1:] = progress[:-1]

    # Compute [block] shaping terms using the selected reward contract.
    if synthesis == REWARD_SYNTHESIS_ADDITIVE:
        shaping_rewards = progress.copy()
    elif synthesis == REWARD_SYNTHESIS_PROGRESS_ONLY:
        if not np.all(masks == 1.0):
            raise ValueError("progress_only requires all masks == 1")
        if not np.all(base_rewards == 0.0):
            raise ValueError("progress_only requires base_rewards == 0")
        shaping_rewards = progress - 1.0
    else:
        if (
            type(block_discount) not in (int, float)
            or not 0.0 < block_discount <= 1.0
            or not isfinite(block_discount)
        ):
            raise ValueError("block_discount must be finite and in (0, 1]")
        if not np.all(masks[:-1] == 1.0):
            raise ValueError("Only the final block can have a zero mask")
        if not np.array_equal(base_rewards, -masks):
            raise ValueError("shifted_pbrs requires base_rewards == -masks")
        alpha = _validate_shaping_alpha(shaping_alpha)
        shaping_rewards = alpha * ((1.0 - prev_progress) - float(block_discount) * masks * (1.0 - progress))

    rewards = base_rewards + shaping_rewards
    return rewards, prev_progress, shaping_rewards
