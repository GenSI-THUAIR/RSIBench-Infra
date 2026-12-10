"""Post-training validation evaluation without model updates, outside training throughput and Gate.

Inputs are a trained RLDriver and config.validation; outputs accuracy, format rate, and mean reward.
Example: evaluate_validation(driver), enabled explicitly by --evaluate on the performance driver.
"""
import hashlib
import json
from pathlib import Path
import statistics


def evaluate_validation(driver):
    cfg = driver.config["validation"]
    data = Path(cfg["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != cfg["jsonl_sha256"]:
        raise ValueError("validation JSONL SHA256 mismatch")
    records = [json.loads(line) for line in data.decode().split("\n") if line.strip()]
    if not records or len(records) != cfg["row_count"]:
        raise ValueError("validation row_count mismatch")
    if type(cfg["do_sample"]) is not bool or type(cfg["n"]) is not int or cfg["n"] <= 0:
        raise ValueError("validation must declare a sampling mode and positive integer n")
    if not cfg["do_sample"] and (cfg["temperature"] != 0 or cfg["n"] != 1):
        raise ValueError("greedy validation requires temperature=0 and n=1")
    previous = driver.workload
    driver.workload = {**previous, "top_p":cfg["top_p"]}
    try:
        groups = driver.sample_batch(records, previous["warmup_steps"]+previous["timed_steps"],
                                     temperature=cfg["temperature"],num_samples=cfg["n"])
        if len(groups) != len(records) or any(len(g["rollouts"]) != cfg["n"] for g in groups):
            raise ValueError("incomplete validation output count")
        scores = [score for group in groups for score in driver.score_group(group)["scores"]]
    finally:
        driver.workload = previous
    result = {"schema":"rl-validation/1","not_for_scoring":True,"dataset":cfg["dataset"],
            "dataset_sha256":cfg["jsonl_sha256"],"sample_count":len(scores),
            "temperature":cfg["temperature"],"top_p":cfg["top_p"],"n":cfg["n"],
            "accuracy":statistics.fmean(float(s["correct"]) for s in scores),
            "format_rate":statistics.fmean(float(s["has_answer_format"]) for s in scores),
            "mean_reward":statistics.fmean(float(s["reward"]) for s in scores)}
    if "log_val_generations" in cfg:
        result["generations"] = [{'prompt': group['record']['prompt'], 'response': rollout['text']}
                                 for group in groups for rollout in group['rollouts']][:cfg['log_val_generations']]
    return result
