import argparse
import json
import logging
import re

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from cs336_alignment.drgrpo_grader import r1_zero_reward_fn, question_only_reward_fn
from cs336_alignment.vllm_utils import VLLMServer

PROJ_ROOT = Path(__file__).parent
PROMPT_DIR = PROJ_ROOT / "prompts"
DATA_FILE = PROJ_ROOT.parent / "data/gsm8k/test.jsonl"

MODE_FACTORY = {
    "question_only":{
        "prompt_file": PROMPT_DIR / "question_only.prompt",
        "grade_fn": question_only_reward_fn,
    },

    "r1_zero":{
        "prompt_file": PROMPT_DIR / "r1_zero.prompt",
        "grade_fn": r1_zero_reward_fn,
    },

    "r1_zero_3_shot":{
        "prompt_file": PROMPT_DIR / "r1_zero_three_shot_gsm8k.prompt",
        "grade_fn": r1_zero_reward_fn,
    }
}

logger = logging.Logger("prompt_llm")

@dataclass
class TestConfig:
    prompt_file: Path
    grade_fn: Callable[..., dict[str, float]] = r1_zero_reward_fn

    def __post_init__(self):
        with open(self.prompt_file, 'r') as f:
            self.prompt = f.read()

def data_loader(cfg:TestConfig ,data_file = DATA_FILE):
    datasets = []
    id = 0
    with open(data_file, "r") as f:
        for line in f:
            if line.strip():
                try:
                    raw_data = json.loads(line)
                    final = re.search(r"####\s*(-?\d+(?:\.\d+)?)", raw_data["answer"])
                    answer = final.group(1)
                    data = {
                        "id" : id,
                        "prompt": cfg.prompt.format(question=raw_data["question"]),
                        "answer": answer,
                    }
                    id += 1
                    datasets.append(data)
                except Exception as e:
                    logger.warning("Skipping bad example: %s", e)
    return datasets

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        type= str,
        choices=MODE_FACTORY.keys(),
    )
    args = parser.parse_args()

    cfg = TestConfig(**MODE_FACTORY[args.mode])
    server = VLLMServer(
        model_id="OLMo-2-0425-1B",
    )
    server.start()

    datasets = data_loader(cfg)
    sample_param = {
        "temperature": 1.0,
        "max_tokens": 512,
        "n": 1,
        "seed": 0,
    }
    if args.mode != "question_only":
        sample_param["stop"] =  ["</answer>"]
        sample_param['include_stop_str_in_output'] = True

    results = {}
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(server.generate_completions,[data['prompt']],sample_param):data["id"]
            for data in datasets
        }

        for future in as_completed(futures):
            id = futures[future]
            data = datasets[id]
            result = future.result()
            grades = cfg.grade_fn(result[0].text,data['answer'])

            if grades["reward"] == 1:
                results["reward"] = results.get("reward", 0) + 1
            elif grades["format_reward"] == 1:
                results["format"] = results.get("format", 0) + 1
            else:
                results["failed"] = results.get("failed", 0) + 1
    print(results)

if __name__ == "__main__":
    main()
    


