"""Validate equal work and report framework phase times for the two timing arms."""
import argparse
import json
import math
import statistics
from pathlib import Path


def summarize(root, steps, arm):
    contract = json.loads((root / "contract.json").read_bytes())
    world = contract["world"]
    questions = contract.get("questions", 12)
    if questions not in (2, 12) or contract.get("samples_per_question", 8) != 8:
        raise ValueError("Unexpected number of questions or samples")
    policy = contract.get("response_policy", "fixed")
    if policy not in ("fixed", "natural") or (policy == "natural" and (questions != 12 or steps != 4)):
        raise ValueError("Unexpected response policy or natural RL workload")
    trajectories = questions * 8
    if world not in (4, 8) or steps < 2 or arm not in ("native", "native-a5", "timing"):
        raise ValueError("Invalid timing arm, world size or update count")
    for i in range(world):
        w = json.loads((root / "workers" / f"dp{i:02d}.json").read_bytes())
        if (w["dp_rank"], w["tp"], w["dp"], w["ep"]) != (i, 1, world, world) or (w["level"] == 3) != (arm == "timing"):
            raise ValueError(f"Unexpected serving worker {i}: {w}")
    all_metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_bytes().splitlines()]
    observations = [s for s in all_metrics if "training/global_step" in s["data"]]
    if [s["step"] for s in observations] != list(range(1, steps + 1)):
        raise ValueError("Timing run did not finish the expected updates")
    times = []
    for obs in observations:
        m = obs["data"]
        if m["prompt_length/min"] != 1024 or m["prompt_length/max"] != 1024 or m["response/aborted_ratio"] != 0:
            raise ValueError(f"Invalid prompt or aborted response at step {obs['step']}")
        generated = m["perf/total_num_tokens"] - trajectories * 1024
        shortest, longest, avg = (m[f"response_length/{k}"] for k in ("min", "max", "mean"))
        if not (0 < shortest <= avg <= longest <= 2048) or not math.isclose(generated, trajectories * avg, abs_tol=0.03):
            raise ValueError(f"Response lengths disagree with observed token count at step {obs['step']}")
        if policy == "fixed" and (shortest != 2048 or generated != trajectories * 2048):
            raise ValueError(f"Incomplete fixed-length generation at step {obs['step']}")
        phases = {key: float(m["timing_s/" + name]) for key, name in (
            ("rollout_s", "gen"), ("actor_s", "update_actor"), ("sync_s", "update_weights"), ("step_s", "step"))}
        if not all(math.isfinite(x) and x > 0 for x in phases.values()):
            raise ValueError(f"Invalid phase timer at step {obs['step']}")
        times.append({"step": obs["step"], **phases, "generated_tokens": int(generated), "mean_response_length": avg,
                      "max_length_fraction": m["response_length/clip_ratio"],
                      "rollout_tokens_per_s": generated / phases["rollout_s"]})
    warm = times[1:]
    return {"arm": arm, "model": contract, "steps": times,
            "mean_excluding_first": {k: statistics.mean(s[k] for s in warm) for k in phases},
            "warm_generated_tokens": sum(s["generated_tokens"] for s in warm),
            "warm_rollout_tokens_per_s": sum(s["generated_tokens"] for s in warm) / sum(s["rollout_s"] for s in warm),
            "generated_tokens_per_step": trajectories * 2048 if policy == "fixed" else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("steps", type=int)
    parser.add_argument("arm", choices=("native", "native-a5", "timing"))
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.steps, args.arm), indent=2))
