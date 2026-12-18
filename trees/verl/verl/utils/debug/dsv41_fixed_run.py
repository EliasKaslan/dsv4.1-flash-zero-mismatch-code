"""Offline asset checks and independent evidence checks for the 1127 Top32 recipe."""
import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open

PROMPT = 1024
RESPONSE = 2048
QUESTIONS = 12
SAMPLES = 8
CP_SIZE = 4
CATALOG_SHA256 = "d1bc4f123c541ad16101e7858d2f0aa27efc82ea9492687ed76d3f41d8d62ff6"


def audit_layers(layers):
    return sorted({0, layers // 2, layers - 1})


def sync_suffixes(layers):
    return {f"layers.{layer}.hc_{part}_{param}" for layer in audit_layers(layers)
            for part in ("attn", "ffn") for param in ("fn", "base", "scale")}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load_json(path):
    return json.loads(path.read_bytes())


def write_record(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, allow_nan=False)


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def preflight(model, parquet, catalog, variant="top32", world=8, questions=QUESTIONS):
    require(questions in (2, QUESTIONS), "Choose two or twelve questions with eight samples per question")
    require(sha_file(catalog) == CATALOG_SHA256, "Fixed prompt catalog SHA256 mismatch")
    require(sha_file(parquet) == load_json(catalog)["parquet_sha256"], "CountBenchQA parquet SHA256 mismatch")
    text = load_json(model / "config.json")["text_config"]
    layers, experts = text["num_hidden_layers"], text["n_routed_experts"]
    require(world in (4, 8), "This CP4 recipe requires four or eight devices")
    if variant == "full-expert-reduced":
        require(1 <= layers < 40 and experts == 384, "Expected a reduced-depth, full 384-expert checkpoint")
    else:
        require(variant == "top32" and layers == 40 and experts == 32, "Expected 40 layers with 32 experts")
    engram = list(text.get("engram_layer_ids") or [])
    require(all(0 <= i < layers for i in engram), "Engram layer outside reduced-depth checkpoint")
    require((model / "tokenizer.json").is_file(), "Checkpoint tokenizer.json missing")
    index_file = model / "model.safetensors.index.json"
    index = load_json(index_file)["weight_map"] if index_file.is_file() else None
    shards = sorted(set(index.values())) if index is not None else sorted(p.name for p in model.glob("*.safetensors"))
    require(shards and all((model / s).is_file() for s in shards), "Missing weight shards")
    # Read only safetensors headers. Follow the same indexed/unindexed formats as the training loader.
    expert_dtypes = set()
    expert_ids = {}
    located = {}
    for shard in shards:
        with safe_open(str(model / shard), framework="pt", device="cpu") as tensors:
            for key in tensors.keys():
                require(key not in located, f"Duplicate checkpoint tensor {key}")
                located[key] = shard
                if ".experts." in key and key.endswith(".weight"):
                    expert_dtypes.add(tensors.get_slice(key).get_dtype())
                    match = re.search(r"(?:^|\.)layers\.(\d+)\.ffn\.experts\.(\d+)\.(\w+)\.weight$", key)
                    if match:
                        layer, expert, projection = match.groups()
                        expert_ids.setdefault((int(layer), projection), set()).add(int(expert))
    require(index is None or all(located.get(k) == v for k, v in index.items()), "Index and shard headers disagree")
    require(expert_dtypes == {"BF16"}, f"Expected BF16 routed expert weights, saw {expert_dtypes}")
    expected = set(range(experts))
    for layer in range(layers):
        for projection in ("w1", "w2", "w3"):
            require(expert_ids.get((layer, projection)) == expected,
                    f"Checkpoint has incomplete routed expert IDs at layer {layer}, projection {projection}")
    return {"model": str(model.resolve()), "variant": variant, "layers": layers, "experts": experts,
            "questions": questions, "samples_per_question": SAMPLES, "engram_layers": engram, "world": world, "cp": CP_SIZE, "sample_layers": audit_layers(layers),
            "config_sha256": sha_file(model / "config.json"), "expert_shards": len(shards)}


def ids_hash(ids):
    return hashlib.sha256(json.dumps(ids.tolist()).encode()).hexdigest()


def signature(prompt, response, rollout):
    return (ids_hash(prompt), ids_hash(response),
            hashlib.sha256(rollout.detach().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes()).hexdigest())


def record_rollout_batch(batch, step):
    root = Path(os.environ["VERL_DSV41_RUN_DIR"])
    rows = load_json(Path(os.environ["VERL_DSV41_FIXED_CATALOG"]))["rows"]
    prompts, responses, scores = (batch.batch[k] for k in ("prompts", "responses", "rollout_log_probs"))
    contract = root / "contract.json"
    questions = load_json(contract).get("questions", QUESTIONS) if contract.is_file() else QUESTIONS
    count = questions * SAMPLES
    require(tuple(prompts.shape) == (count, PROMPT) and tuple(responses.shape) == (count, RESPONSE),
            f"Expected {count} trajectories with exactly 1024 prompt and 2048 response positions")
    attention, mask = batch.batch["attention_mask"], batch.batch["response_mask"]
    require(tuple(attention.shape) == (count, PROMPT + RESPONSE) and bool((attention == 1).all())
            and mask.shape == responses.shape and bool((mask == 1).all()), "Padding or masked generated tokens")
    require(scores.dtype == torch.float32 and scores.shape == responses.shape and bool(scores.isfinite().all()),
            "Missing original finite rollout FP32 scores")
    indices = [str(info["index"]) for info in batch.non_tensor_batch["extra_info"]]
    require(len(indices) == count and len(set(indices)) == questions and set(Counter(indices).values()) == {SAMPLES},
            f"Expected {questions} distinct CountBenchQA questions with eight trajectories each")
    receipts = []
    for i, idx in enumerate(indices):
        sig = signature(prompts[i], responses[i], scores[i])
        require(sig[0] == rows[idx]["prompt_ids_sha256"], f"Expanded image prompt differs for row {idx}")
        receipts.append(sig)
    offsets = {p.name: p.stat().st_size for p in (root / "sync").glob("*.jsonl")}
    record = {"rows": receipts, "sync_offsets": offsets}
    advantages = batch.batch.get("advantages")
    if advantages is not None:
        record["nonzero_response_advantages"] = int(advantages[mask.bool()].count_nonzero())
    rewards = batch.batch.get("token_level_rewards")
    if rewards is not None:
        record["sequence_rewards"] = rewards.sum(-1).tolist()
    write_record(root / "before_actor" / f"{step}.json", record)


def verify_dump(path, step, executions, source_ranks):
    with safe_open(str(path), framework="pt", device="cpu") as source:
        meta = source.metadata()
        rank = int(meta["rank"])
        require(int(meta["step"]) == step and rank in source_ranks and meta["requires_grad"] == "true"
                and meta["phase"] == "before_optimizer" and meta["deterministic_level"] == "3"
                and meta["source"] == "actual_actor_grad_forward_vs_actual_rollout", f"Wrong provenance in {path.name}")
        eid = meta["execution_id"]
        require(eid and eid not in executions, f"Duplicate Actor execution {eid}")
        executions.add(eid)
        a, r, mask, ids = (source.get_tensor(k) for k in ("actor_log_probs", "rollout_log_probs", "response_mask", "input_ids"))
        require(a.shape == r.shape == mask.shape == (1, RESPONSE) and mask.dtype == torch.bool and bool(mask.all()),
                f"Wrong microbatch, response length or mask in {path.name}")
        require(a.dtype == r.dtype == torch.float32 and bool(a.isfinite().all()) and bool(r.isfinite().all()),
                f"Nonfinite or non-FP32 raw scores in {path.name}")
        different = int((a.view(torch.int32) != r.view(torch.int32)).sum())
        require(different == 0, f"{different} unequal FP32 tokens in {path.name}")
        if ids.ndim == 1:
            require(source.get_tensor("input_offsets").tolist() == [0, PROMPT + RESPONSE], "Invalid packed input offsets")
        require(tuple(ids.shape) in {(PROMPT + RESPONSE,), (1, PROMPT + RESPONSE)} and ids.dtype in (torch.int32, torch.int64),
                "Actor trajectory must contain the complete integer prompt and response IDs")
        ids = ids.reshape(-1)
        return rank, signature(ids[:PROMPT], ids[PROMPT:], r[0])


def verify(root, steps):
    require(steps >= 2, "At least two updates are required for a post-sync rollout")
    contract_file = root / "contract.json"
    # 1127 eight-device archives predate the per-run model contract.
    contract = load_json(contract_file) if contract_file.is_file() else {"world": 8, "cp": 4, "layers": 40}
    require(contract.get("response_policy", "fixed") == "fixed", "Fixed-token verification requires fixed responses")
    world, cp_size = contract["world"], contract["cp"]
    require(world in (4, 8) and cp_size == CP_SIZE, "Invalid CP4 topology")
    questions = contract.get("questions", QUESTIONS)
    require(questions in (2, QUESTIONS) and contract.get("samples_per_question", SAMPLES) == SAMPLES, "Wrong batch")
    source_ranks = tuple(range(0, world, cp_size))
    suffixes = sync_suffixes(contract["layers"])
    workers = [load_json(root / "workers" / f"dp{i:02d}.json") for i in range(world)]
    require(all((w["dp_rank"], w["tp"], w["dp"], w["ep"], w["level"]) == (i, 1, world, world, 3)
                for i, w in enumerate(workers)), "Effective rollout topology or deterministic level differs")
    actors = [load_json(root / "actors" / f"rank{i:03d}.json") for i in range(world)]
    require(all((a["rank"], a["sizes"], a["level"], a["cp_rank"]) == (i, [1, world, world, cp_size], 3, i % cp_size)
                for i, a in enumerate(actors)), "Unexpected Actor TP/FSDP/EP/CP mesh or deterministic level")
    for i in range(world):
        cp = load_json(root / "cp_scores" / f"rank{i:03d}.json")
        require((cp["rank"], cp["cp_rank"], cp["gathered_scores"]) == (i, i % 4, PROMPT + RESPONSE)
                and cp["local_shape"][:2] == [1, math.ceil((PROMPT + RESPONSE) / 4)],
                f"Actor rank {i} did not score its own CP stripe")
    pids = [w["pid"] for w in workers]
    require(len(set(pids)) == world, "Missing or duplicate rollout worker process")
    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_bytes().splitlines()]
    require([m["step"] for m in metrics if "training/global_step" in m["data"]] == list(range(1, steps + 1)),
            "Missing or repeated completed trainer steps")
    updates = [[json.loads(line) for line in (root / "updates" / f"rank{i:03d}.jsonl").read_bytes().splitlines()]
               for i in range(world)]
    require(all(len(u) == steps for u in updates), "Missing or repeated optimizer calls")
    executions = set()
    reports = []
    for step in range(1, steps + 1):
        batch = load_json(root / "before_actor" / f"{step}.json")
        ranks, rows = Counter(), Counter()
        for path in sorted((root / "raw").glob(f"step{step:06d}_*.safetensors")):
            rank, sig = verify_dump(path, step, executions, source_ranks)
            ranks[rank] += 1
            rows[sig] += 1
        require(ranks == {i: questions * SAMPLES // len(source_ranks) for i in source_ranks}, f"Missing CP source rows at step {step}: {ranks}")
        require(rows == Counter(map(tuple, batch["rows"])), f"Rollout and Actor trajectories/scores differ at step {step}")
        changed = 0
        for i, records in enumerate(updates):
            u = records[step - 1]
            require((u["rank"], u["optimizer_call"]) == (i, step) and math.isfinite(u["grad_norm"]) and
                    u["source"] == "actual_optimizer_owned_parameter_shards_before_and_after_step" and u["parameters"]
                    and all(p["finite"] for p in u["parameters"]), f"Invalid optimizer evidence for rank {i}, step {step}")
            changed += u["changed_sample_elements"]
        if changed == 0:
            require(batch.get("nonzero_response_advantages") == 0 and
                    all(records[step - 1]["grad_norm"] == 0 for records in updates),
                    f"No sampled optimizer-owned parameter changed at step {step}")
        after = load_json(root / "before_actor" / f"{step + 1}.json")["sync_offsets"] if step < steps else {}
        for pid in pids:
            path = root / "sync" / f"{pid}.jsonl"
            start = batch["sync_offsets"].get(path.name, 0)
            end = after[path.name] if step < steps else path.stat().st_size
            require(end > start, f"Missing weight sync for worker {pid}, step {step}")
            with path.open("rb") as stream:
                stream.seek(start)
                received = [json.loads(line) for line in stream.read(end - start).splitlines()]
            require(Counter(x["suffix"] for x in received) == Counter(suffixes)
                    and all(x["status"] == "equal" and x["source_dtype"] == x["target_dtype"] == "torch.float32"
                            and x["expected_sha256"] == x["actual_sha256"] for x in received),
                    f"Sensitive weights differ or coverage is incomplete for worker {pid}, step {step}")
        reports.append({"step": step, "trajectories": sum(ranks.values()), "tokens": sum(ranks.values()) * RESPONSE,
                        "bit_mismatches": 0, "changed_optimizer_samples": changed})
    require(any(r["changed_optimizer_samples"] > 0 for r in reports[:-1]),
            "Missing a verified rollout after a measured parameter update")
    return {"steps": reports, "total_generated_tokens": sum(r["tokens"] for r in reports), "bit_mismatches": 0}


def main():
    parser = argparse.ArgumentParser(__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("preflight")
    for field in ("model", "parquet", "catalog"):
        check.add_argument(field, type=Path)
    check.add_argument("--variant", choices=("top32", "full-expert-reduced"), default="top32")
    check.add_argument("--world", type=int, choices=(4, 8), default=8)
    check.add_argument("--questions", type=int, choices=(2, QUESTIONS), default=QUESTIONS)
    check.add_argument("--response-policy", choices=("fixed", "natural"), default="fixed")
    review = commands.add_parser("verify")
    review.add_argument("run", type=Path)
    review.add_argument("steps", type=int)
    args = parser.parse_args()
    if args.command == "preflight":
        record = preflight(args.model, args.parquet, args.catalog, args.variant, args.world, args.questions)
        record["response_policy"] = args.response_policy
        print(json.dumps(record, indent=2))
    else:
        print(json.dumps(verify(args.run, args.steps), indent=2))


if __name__ == "__main__":
    main()
