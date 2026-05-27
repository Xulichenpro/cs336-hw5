import torch

from torch.optim import Optimizer

from cs336_alignment.grpo_loss import *
from cs336_alignment.tokenizer import *

def grpo_train_step(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    optimizer: Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    # Reward normalization
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    # Importance reweighting and clipping
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    # Loss normalization
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    
    batch_size = len(repeated_ground_truths)
    micro_batch_size = batch_size // gradient_accumulation_steps
    device = model.device

    assert batch_size % gradient_accumulation_steps == 0
    assert micro_batch_size % group_size == 0

    loss = 0.0
    optimizer.zero_grad()

    metadata = {"avg_rewards":0.0, "avg_format_rewards":0.0, }

    for t in range(gradient_accumulation_steps):
        token_dict = tokenize_prompt_and_output(
            repeated_prompts[t * micro_batch_size: (t + 1) * micro_batch_size],
            rollout_responses[t * micro_batch_size: (t + 1) * micro_batch_size],
            tokenizer,
        )
        input_ids = token_dict["input_ids"].to(device)
        labels = token_dict["labels"].to(device)
        response_mask = token_dict["response_mask"].to(device)

        logp_dict = get_response_log_probs(
            model,
            input_ids,
            labels,
        )
        log_probs = logp_dict["log_probs"]
        
        rewards, rewards_meta = compute_rollout_rewards(
            reward_fn,
            rollout_responses[t * micro_batch_size: (t + 1) * micro_batch_size],
            repeated_ground_truths[t * micro_batch_size: (t + 1) * micro_batch_size],
        )
        rewards = rewards.to(device)
        metadata["avg_rewards"] += rewards_meta["avg_total_reward"] * micro_batch_size / batch_size
        metadata["avg_format_rewards"] += rewards_meta["avg_format_reward"] * micro_batch_size / batch_size


        advantages, adv_meta = compute_group_normalized_rewards(
            rewards,
            group_size,
            baseline=baseline,
            advantage_eps=advantage_eps,
            advantage_normalizer=advantage_normalizer,
        )

        old_p = old_log_probs[t * micro_batch_size: (t + 1) * micro_batch_size] if old_log_probs is not None else None
        per_token_policy_gradient_loss, per_grad_meta = compute_policy_gradient_loss(
            advantages,
            log_probs,
            importance_reweighting_method=importance_reweighting_method,
            old_log_probs=old_p,
            cliprange=cliprange,
            response_mask=response_mask,
        )

        micro_loss = aggregate_loss_across_microbatch(
            per_token_policy_gradient_loss,
            response_mask,
            loss_normalization=loss_normalization,
            normalization_constant=normalization_constant,
        )

        micro_loss *= micro_batch_size / batch_size
        micro_loss.backward()
        loss += micro_loss.detach()

    if max_grad_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
  
    optimizer.step()

    metadata["loss"] = loss.detach().item()
    metadata["max_grad_norm"] = max_grad_norm
    
    return loss, metadata
