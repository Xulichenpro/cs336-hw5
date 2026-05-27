import argparse
import json
import torch
import yaml

from pathlib import Path
from torch.optim import Optimizer

from cs336_alignment.checkpoint import get_model_and_tokenizer
from cs336_alignment.grpo_loss import *
from cs336_alignment.tokenizer import *
from cs336_alignment.vllm_utils import VLLMServer
from cs336_alignment.prompt_lm import TestConfig, data_loader
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn

PROJ_ROOT = Path(__file__).parent
DATA_DIR = PROJ_ROOT.parent / "data/gsm8k"
TRAIN_FILE = DATA_DIR / "train.jsonl"
VAL_FILE = DATA_DIR / "test.jsonl"
PROMPT_FILE = PROJ_ROOT / "prompts/r1_zero.prompt"
CONFIG_FILE = PROJ_ROOT / "configs/grpo.yml"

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
    token_entropy = 0.0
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
            return_token_entropy=True,
        )
        log_probs = logp_dict["log_probs"]
        micro_token_entropy = torch.mean(logp_dict["token_entropy"]).item()
        token_entropy += micro_token_entropy * micro_batch_size / batch_size

        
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
    metadata["token_entropy"] = token_entropy
    metadata["max_grad_norm"] = max_grad_norm
    
    return loss, metadata

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-file",
        type=str,
        default=str(TRAIN_FILE),
    )
    parser.add_argument(
        "--val-file",
        type=str,
        default=str(VAL_FILE),
    )
    parser.add_argument(
        "--prompt-file",
        type=str,
        default=str(PROMPT_FILE),
    )
    parser.add_argument(
        "--config-file",
        type=str,
        default=str(CONFIG_FILE),
    )
    args = parser.parse_args()

    try:
        with open(args.config_file, 'r') as f:
            cfg = yaml.safe_load(f)
    except Exception as e:
        print(f"Fail to load config file.\n{e}")
        return

    test_cfg = TestConfig(args.prompt_file,r1_zero_reward_fn)
    train = data_loader(test_cfg, args.train_file)
    val = data_loader(test_cfg,args.val_file)
    train = train[:cfg["data"]["max_train_samples"]]
    val = val[:cfg["data"]["max_val_samples"]]

    model_name = cfg["model"]["name"]
    model, tokenizer = get_model_and_tokenizer(
        model_name,
        "cuda:0",
    )
    
    sample_param = {
        "temperature": cfg["vllm"]["temperature"],
        "max_tokens": cfg["vllm"]["max_tokens"],
        "n": 1,
        "seed": 0,
        "stop":["</answer>"],
        "include_stop_str_in_output":True,
    }
    server = VLLMServer(
        model_name
    )

    server.start()
    server.init_weight_sync(model.device)

    lr = cfg["grpo"]["lr"]
    weight_decay = cfg["grpo"]["weight_decay"]
    group_size = cfg["grpo"]["group_size"]
    gradient_accumulation_steps = cfg["grpo"]["gradient_accumulation_steps"]
    rollout_batch_size = cfg["grpo"]["rollout_batch_size"]
    max_grad_norm = cfg["grpo"]["max_grad_norm"]
    eval_interval = cfg["grpo"]["eval_interval"]
    num_rollout_steps = cfg["grpo"]["num_rollout_steps"]

    train = train[:len(train) // rollout_batch_size * rollout_batch_size]
    assert len(train) > 0
    assert len(train) % rollout_batch_size == 0

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay
    )
    for t in range(num_rollout_steps):
        num_batches = len(train) // rollout_batch_size
        batch_idx = t % num_batches
        prompt_batch_size = rollout_batch_size // group_size
        start = batch_idx * prompt_batch_size
        sub_train = train[start:start + prompt_batch_size]
        prompts = [data["prompt"] for data in sub_train for _ in range(group_size)]
        ground_truths = [data["answer"] for data in sub_train for _ in range(group_size)]
        responses = server.generate_completions(prompts, sample_param, batch_size=16)
        responses = [response.text for response in responses]

        loss, metadata = grpo_train_step(
            model,
            tokenizer,
            optimizer,
            gradient_accumulation_steps,
            max_grad_norm,
            r1_zero_reward_fn,
            prompts,
            responses,
            ground_truths,
            group_size,
        )
        server.sync_policy_weights(model)

        if t % eval_interval == 0:
            eval_prompts = [data["prompt"] for data in val]
            eval_answer = [data["answer"] for data in val]
            eval_responses = server.generate_completions(eval_prompts, sample_param, batch_size=8)
            eval_responses = [response.text for response in eval_responses]
            rewards, meta_r = compute_rollout_rewards(r1_zero_reward_fn, eval_responses, eval_answer)
    server.stop()

if __name__ == "__main__":
    main()



