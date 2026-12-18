import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from verl.utils.debug import dsv41_fixed_run as audit


def emit_run(root, monkeypatch, world=8, layers=40):
    # Shrink only the sequence and batch dimensions. The two CP source ranks
    # and all eight optimizer/sync participants are the production topology.
    for field, value in {"PROMPT": 3, "RESPONSE": 4, "QUESTIONS": 2, "SAMPLES": 1}.items():
        monkeypatch.setattr(audit, field, value)
    prompts = torch.tensor([[11, 12, 13], [21, 22, 23]])
    replies = torch.tensor([[14, 15, 16, 17], [24, 25, 26, 27]])
    scores = torch.tensor([[0.0, -1.0, -2.0, -3.0], [-1.5, -2.5, -3.5, -4.5]])
    catalog = root / "catalog.json"
    audit.write_record(catalog, {"rows": {str(i): {"prompt_ids_sha256": audit.ids_hash(p)} for i, p in enumerate(prompts)}})
    monkeypatch.setenv("VERL_DSV41_FIXED_CATALOG", str(catalog))
    monkeypatch.setenv("VERL_DSV41_RUN_DIR", str(root))
    if world != 8 or layers != 40:
        audit.write_record(root / "contract.json", {"world": world, "cp": 4, "layers": layers})
    for i in range(world):
        audit.write_record(root / "workers" / f"dp{i:02d}.json", {"dp_rank": i, "tp": 1, "dp": world, "ep": world, "level": 3, "pid": 10 + i})
        audit.write_record(root / "cp_scores" / f"rank{i:03d}.json", {"rank": i, "cp_rank": i % 4, "gathered_scores": 7, "local_shape": [1, 2, 9]})
        audit.write_record(root / "actors" / f"rank{i:03d}.json", {"rank": i, "level": 3, "sizes": [1, world, world, 4], "cp_rank": i % 4})
    for subdir in ("sync", "raw", "updates"):
        (root / subdir).mkdir()
    batch = SimpleNamespace(batch={"prompts": prompts, "responses": replies, "attention_mask": torch.ones(2, 7),
                                   "response_mask": torch.ones(2, 4), "rollout_log_probs": scores},
                            non_tensor_batch={"extra_info": [{"index": 0}, {"index": 1}]})
    for step in (1, 2):
        audit.record_rollout_batch(batch, step)
        for i, rank in enumerate((0, 4) if world == 8 else (0, 0)):
            raw = {"actor_log_probs": scores[i:i+1].clone(), "rollout_log_probs": scores[i:i+1].clone(),
                   "response_mask": torch.ones((1, 4), dtype=torch.bool),
                   "input_ids": torch.cat([prompts[i], replies[i]]), "input_offsets": torch.tensor([0, 7])}
            meta = {"step": str(step), "rank": str(rank), "deterministic_level": "3", "requires_grad": "true",
                    "phase": "before_optimizer", "source": "actual_actor_grad_forward_vs_actual_rollout",
                    "execution_id": f"{step}-{i}"}
            save_file(raw, str(root / "raw" / f"step{step:06d}_rank{rank}{'_second' if i and world == 4 else ''}.safetensors"), metadata=meta)
        for i in range(world):
            with (root / "updates" / f"rank{i:03d}.jsonl").open("a") as stream:
                update = {"rank": i, "optimizer_call": step, "grad_norm": 0.125, "parameters": [{"finite": True}],
                          "source": "actual_optimizer_owned_parameter_shards_before_and_after_step", "changed_sample_elements": 3}
                print(json.dumps(update), file=stream)
            with (root / "sync" / f"{10+i}.jsonl").open("a") as stream:
                for suffix in audit.sync_suffixes(layers):
                    print(json.dumps({"suffix": suffix, "status": "equal", "source_dtype": "torch.float32",
                                      "target_dtype": "torch.float32", "expected_sha256": "a", "actual_sha256": "a"}), file=stream)
        with (root / "metrics.jsonl").open("a") as stream:
            print(json.dumps({"step": step, "data": {"training/global_step": step}}), file=stream)
    return batch


@pytest.mark.parametrize("fault", ["none", "signed_zero", "nan", "masked", "missing", "wrong_ids", "stale_sync", "missing_update"])
def test_complete_run_and_negative_controls(tmp_path: Path, monkeypatch, fault):
    emit_run(tmp_path, monkeypatch)
    path = tmp_path / "raw" / "step000002_rank0.safetensors"
    if fault in {"signed_zero", "nan", "masked", "wrong_ids"}:
        with audit.safe_open(str(path), framework="pt") as source:
            data = {key: source.get_tensor(key).clone() for key in source.keys()}
            meta = source.metadata()
        if fault == "signed_zero":
            data["actor_log_probs"][0, 0] = -0.0
        if fault == "nan":
            data["rollout_log_probs"][0, 0] = float("nan")
        if fault == "masked":
            data["response_mask"][0, 0] = False
        if fault == "wrong_ids":
            data["input_ids"][-1] += 1
        save_file(data, str(path), metadata=meta)
    if fault == "missing":
        path.unlink()
    if fault == "stale_sync":
        path = tmp_path / "sync" / "10.jsonl"
        path.write_bytes(path.read_bytes()[:path.stat().st_size // 2])
    if fault == "missing_update":
        path = tmp_path / "updates" / "rank007.jsonl"
        path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
    if fault == "none":
        assert audit.verify(tmp_path, 2)["total_generated_tokens"] == 16
    else:
        with pytest.raises(ValueError):
            audit.verify(tmp_path, 2)


def test_four_card_reduced_depth_recovers_all_rows_from_one_cp_source(tmp_path, monkeypatch):
    emit_run(tmp_path, monkeypatch, world=4, layers=4)
    assert audit.verify(tmp_path, 2)["total_generated_tokens"] == 16
    assert audit.audit_layers(4) == [0, 2, 3]
    assert audit.audit_layers(1) == [0]


@pytest.mark.parametrize("flat_steps", [(2,), (1, 2)])
def test_flat_reward_step_requires_an_observed_update_before_a_later_rollout(tmp_path, monkeypatch, flat_steps):
    emit_run(tmp_path, monkeypatch, world=4, layers=4)
    for step in flat_steps:
        receipt = tmp_path / "before_actor" / f"{step}.json"
        record = json.loads(receipt.read_bytes())
        record["nonzero_response_advantages"] = 0
        receipt.write_text(json.dumps(record))
    for shard in (tmp_path / "updates").glob("*.jsonl"):
        updates = [json.loads(line) for line in shard.read_bytes().splitlines()]
        for step in flat_steps:
            updates[step - 1].update(grad_norm=0, changed_sample_elements=0)
        shard.write_text("".join(json.dumps(u) + "\n" for u in updates))
    if flat_steps == (2,):
        assert audit.verify(tmp_path, 2)["steps"][-1]["changed_optimizer_samples"] == 0
    else:
        with pytest.raises(ValueError, match="after a measured parameter update"):
            audit.verify(tmp_path, 2)


@pytest.mark.parametrize(("variant", "layers", "experts"), [("top32", 40, 32), ("full-expert-reduced", 4, 384)])
def test_preflight_rejects_partial_expert_checkpoints(tmp_path, monkeypatch, variant, layers, experts):
    model = tmp_path / "model"
    model.mkdir()
    audit.write_record(model / "config.json", {"text_config": {"n_routed_experts": experts, "num_hidden_layers": layers}})
    (model / "tokenizer.json").write_text("{}")
    source = tmp_path / "data.parquet"
    source.write_bytes(b"fixed fixture")
    catalog = tmp_path / "catalog.json"
    audit.write_record(catalog, {"parquet_sha256": audit.sha_file(source)})
    monkeypatch.setattr(audit, "CATALOG_SHA256", audit.sha_file(catalog))
    values = {f"layers.{i}.ffn.experts.{e}.{w}.weight": torch.zeros(1, dtype=torch.bfloat16)
              for i in range(layers) for e in range(experts) for w in ("w1", "w2", "w3")}
    weights = model / "weights.safetensors"
    save_file(values, str(weights))
    spec = audit.preflight(model, source, catalog, variant, world=4)
    assert (spec["world"], spec["layers"], spec["experts"]) == (4, layers, experts)
    del values[f"layers.{layers - 1}.ffn.experts.{experts - 1}.w3.weight"]
    save_file(values, str(weights))
    with pytest.raises(ValueError, match="incomplete routed expert IDs"):
        audit.preflight(model, source, catalog, variant, world=4)
