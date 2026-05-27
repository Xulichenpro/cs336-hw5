import torch

from transformers import PreTrainedTokenizer, PreTrainedModel

def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizer,
) -> dict[str, torch.Tensor]:
    
    prompt = tokenizer(
        prompt_strs,
        add_special_tokens=False,
        padding=False,
    )
    prompt = prompt["input_ids"]

    input_idx = [
        [i,j - 1]  for i,p in enumerate(prompt) for j in range(1, len(p))
    ]
    
    input_idx = torch.tensor(input_idx)
    
    text = [
        input + output for input,output in zip(prompt_strs, output_strs)
    ]
    token_ids = tokenizer(
        text,
        add_special_tokens=False,
        padding=True,
        return_tensors="pt",
    )
    token_ids = token_ids["input_ids"]

    input_ids = token_ids[:,0:-1]
    labels = token_ids[:,1:]


    response_mask = labels != tokenizer.pad_token_id
    response_mask[input_idx[:, 0], input_idx[:, 1]]  = False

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