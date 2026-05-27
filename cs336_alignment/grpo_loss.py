import torch

from typing import Callable, Literal
from einops import rearrange

def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    #reward_fn: Callable[[str, str], dict[str, float]] Scores the rollout responses against the 
    #ground truths, producing a dict with keys "reward", "format_reward", and "answer_reward".
    
    rewards = []
    avg_reward, avg_format_reward = 0.0, 0.0

    for rollout, truth in zip(rollout_responses, repeated_ground_truths):
        reward_dict = reward_fn(rollout, truth)
        reward = reward_dict.get("reward", 0)
        format_reward = reward_dict.get("format_reward", 0)

        avg_reward += reward
        avg_format_reward += format_reward
        rewards.append(reward)

    metadata = {
        "avg_total_reward": avg_reward,
        "avg_format_reward": avg_format_reward,
    }

    return torch.tensor(rewards), metadata

def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    total = raw_rewards.shape[0]
    batch_size = total // group_size

    rewards = rearrange(
        raw_rewards,
        "(B G) -> B G",
        B=batch_size,
        G=group_size,
    )
    mean = torch.mean(rewards, dim=-1, keepdim=True)
    std = torch.std(rewards, dim=-1, keepdim=True)
    max_rewards = torch.max(rewards, dim=-1, keepdim=True)
    min_rewards = torch.min(rewards, dim=-1, keepdim=True)

    base = 0
    normalizer = 0

    if baseline == "mean":
        base = mean

    if advantage_normalizer == "std":
        normalizer = std

    advantages = (rewards - base) / (normalizer + advantage_eps)
    advantages = rearrange(
        advantages,
        "B G -> (B G)",
    )

    metadata = {
        "mean": mean,
        "std": std,
        "max_rewards": max_rewards,
        "min_rewards": min_rewards,
    }

    return advantages, metadata

def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor, # B * 1
    policy_log_probs: torch.Tensor, #B * S
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if len(raw_rewards_or_advantages.shape) == 1:
        raw_rewards_or_advantages = raw_rewards_or_advantages.unsqueeze(dim=-1)

    per_token_policy_gradient_loss = - policy_log_probs * raw_rewards_or_advantages
    metadata = {}

    return per_token_policy_gradient_loss, metadata
def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    if loss_normalization == "sequence":
        per_pos_loss = torch.where(mask, per_token_policy_gradient_loss, 0)
        loss = torch.mean(torch.sum(per_pos_loss, dim=-1) / torch.sum(mask, dim=-1))
        return loss
    else:
        raise NotImplementedError