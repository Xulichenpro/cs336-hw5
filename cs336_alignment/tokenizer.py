import torch

from transformers import PreTrainedTokenizer, PreTrainedModel

def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizer,
) -> dict[str, torch.Tensor]:
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompt_ids = tokenizer(
        prompt_strs,
        add_special_tokens=False,
        padding=False,
    )["input_ids"]

    output_ids = tokenizer(
        output_strs,
        add_special_tokens=False,
        padding=False,
    )["input_ids"]

    combined_ids = []
    prompt_lens = []

    for p, o in zip(prompt_ids, output_ids):
        ids = p + o
        combined_ids.append(ids)
        prompt_lens.append(len(p))

    max_len = max(len(ids) for ids in combined_ids)
    pad_id = tokenizer.pad_token_id

    token_ids = torch.tensor([
        ids + [pad_id] * (max_len - len(ids))
        for ids in combined_ids
    ], dtype=torch.long)

    input_ids = token_ids[:, :-1]
    labels = token_ids[:, 1:]

    response_mask = labels != pad_id

    for i, prompt_len in enumerate(prompt_lens):
        prompt_label_len = max(prompt_len - 1, 0)
        response_mask[i, :prompt_label_len] = False

    return {
        "input_ids": input_ids,
        "labels": labels,
        "response_mask": response_mask,
    }

def get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    logits = model(input_ids).logits
    labels = labels.unsqueeze(dim = -1)
    probs = torch.softmax(logits, dim=-1)
    prob = torch.gather(probs, dim=-1, index=labels).squeeze(-1)
    log_prob = torch.log(prob)
    res = {"log_probs": log_prob}

    if return_token_entropy:
        res["token_entropy"] = - torch.sum(probs * torch.log(probs), dim=-1)
    
    return res