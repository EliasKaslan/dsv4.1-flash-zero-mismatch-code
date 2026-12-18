# Copyright 2026
# Licensed under the Apache License, Version 2.0 (the "License");
"""Negative controls for bypass-mode independent score auditing."""

import pytest
import torch

from verl.utils.debug.train_rollout_consistency import audit_train_rollout_logprobs


def test_independent_values_and_token_weighted_statistics():
    actor = torch.tensor([[-1.0, -2.0, -8.0]], requires_grad=True)
    rollout = torch.tensor([[-1.0, -2.25, -1000.0]])
    result = audit_train_rollout_logprobs(actor, rollout, torch.tensor([[True, True, False]]), step=1, strict=False)
    assert result == {"valid_tokens": 2, "bit_mismatches": 1, "logpdiff_abs_sum": 0.25, "logpdiff_max": 0.25}
    actor.square().sum().backward()
    assert torch.equal(actor.grad, torch.tensor([[-2.0, -4.0, -16.0]]))


def test_bypass_alias_does_not_hide_different_actual_actor_scores():
    rollout = torch.tensor([[-1.0, -2.0]])
    old_log_probs = rollout
    assert old_log_probs.data_ptr() == rollout.data_ptr()
    actor = torch.tensor([[-1.0, -2.125]], requires_grad=True)
    with pytest.raises(AssertionError, match="FP32 bit mismatch"):
        audit_train_rollout_logprobs(actor, rollout, torch.ones_like(rollout, dtype=torch.bool), step=1, strict=True)


def test_signed_zero_is_a_real_bit_mismatch():
    actor = torch.tensor([[0.0]], requires_grad=True)
    rollout = torch.tensor([[-0.0]])
    with pytest.raises(AssertionError, match="FP32 bit mismatch"):
        audit_train_rollout_logprobs(actor, rollout, torch.tensor([[True]]), step=1, strict=True)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nonfinite_valid_score_fails_even_without_strict_mode(bad):
    with pytest.raises(ValueError, match="nonfinite, empty"):
        audit_train_rollout_logprobs(
            torch.tensor([[bad]], requires_grad=True), torch.zeros(1, 1), torch.tensor([[True]]), step=1, strict=False
        )


def test_empty_mask_is_not_success():
    with pytest.raises(ValueError, match="nonfinite, empty"):
        audit_train_rollout_logprobs(
            torch.zeros(1, 2, requires_grad=True),
            torch.zeros(1, 2),
            torch.zeros(1, 2, dtype=torch.bool),
            step=1,
            strict=True,
        )


def test_detached_actor_and_lower_precision_are_rejected():
    with pytest.raises(ValueError, match="gradient-enabled"):
        audit_train_rollout_logprobs(torch.zeros(1, 1), torch.zeros(1, 1), torch.tensor([[True]]), step=1, strict=True)
    with pytest.raises(TypeError, match="original FP32"):
        audit_train_rollout_logprobs(
            torch.zeros(1, 1, dtype=torch.bfloat16, requires_grad=True),
            torch.zeros(1, 1),
            torch.tensor([[True]]),
            step=1,
            strict=True,
        )


def test_dump_records_independent_execution_and_original_values(tmp_path):
    from safetensors import safe_open

    actor = torch.tensor([[-0.125, -1.5]], requires_grad=True)
    rollout = actor.detach().clone()
    audit_train_rollout_logprobs(
        actor,
        rollout,
        torch.tensor([[True, True]]),
        step=7,
        strict=True,
        dump_dir=str(tmp_path),
        input_ids=torch.tensor([[4, 5, 6]]),
    )
    paths = list(tmp_path.glob("step000007_rank000_*.safetensors"))
    assert len(paths) == 1
    with safe_open(str(paths[0]), framework="pt") as saved:
        assert saved.metadata()["source"] == "actual_actor_grad_forward_vs_actual_rollout"
        assert saved.metadata()["phase"] == "before_optimizer"
        assert torch.equal(saved.get_tensor("actor_log_probs"), actor.detach())
        assert torch.equal(saved.get_tensor("rollout_log_probs"), rollout)
        assert torch.equal(saved.get_tensor("input_ids"), torch.tensor([[4, 5, 6]]))


def test_bypass_loss_configuration_survives_worker_serialization():
    import pickle

    from omegaconf import OmegaConf

    from verl.trainer.config.algorithm import RolloutCorrectionConfig
    from verl.trainer.ppo.rollout_corr_helper import apply_bypass_mode, configure_bypass_policy_loss
    from verl.utils import omega_conf_to_dataclass
    from verl.workers.config import PolicyLossConfig

    policy = OmegaConf.structured(PolicyLossConfig())
    correction = OmegaConf.structured(RolloutCorrectionConfig(bypass_mode=True, rollout_is=None))
    policy._target_ = "verl.workers.config.PolicyLossConfig"
    correction._target_ = "verl.trainer.config.algorithm.RolloutCorrectionConfig"
    configure_bypass_policy_loss(policy, correction)
    # Ray workers receive a serialized config and capture a dataclass in ppo_loss.
    worker_policy = omega_conf_to_dataclass(pickle.loads(pickle.dumps(policy)))
    assert worker_policy.loss_mode == "bypass_mode"
    assert worker_policy.rollout_correction.bypass_mode
    assert worker_policy.rollout_correction.rollout_is is None
    # Changing the driver after serialization cannot select the worker's loss.
    policy.loss_mode = "vanilla"
    assert worker_policy.loss_mode == "bypass_mode"

    from verl import DataProto

    rollout = torch.tensor([[-0.5]])
    batch = DataProto.from_dict(tensors={"rollout_log_probs": rollout})
    apply_bypass_mode(batch, correction, policy)
    assert batch.batch["old_log_probs"].data_ptr() == rollout.data_ptr()
    assert policy.loss_mode == "bypass_mode"


def test_actual_ppo_loss_audits_shifted_response_and_preserves_gradient():
    from tensordict import TensorDict

    from verl.trainer.config.algorithm import RolloutCorrectionConfig
    from verl.utils import tensordict_utils as tu
    from verl.workers.config import ActorConfig, PolicyLossConfig
    from verl.workers.utils.losses import ppo_loss

    policy = PolicyLossConfig(
        loss_mode="bypass_mode",
        rollout_correction=RolloutCorrectionConfig(bypass_mode=True, rollout_is=None),
        train_rollout_logprob_audit=True,
        train_rollout_logprob_strict=True,
    )
    config = ActorConfig(strategy="fsdp", rollout_n=2, policy_loss=policy, ppo_micro_batch_size_per_gpu=1)
    data = TensorDict(
        {
            "prompts": torch.tensor([[1, 2]]),
            "responses": torch.tensor([[3, 4]]),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
            "input_ids": torch.tensor([[1, 2, 3, 4]]),
            "response_mask": torch.ones(1, 2),
            "old_log_probs": torch.tensor([[-0.5, -1.0]]),
            "rollout_log_probs": torch.tensor([[-0.5, -1.0]]),
            "advantages": torch.tensor([[1.0, -1.0]]),
        },
        batch_size=[1],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=2, global_batch_size=1, train_rollout_audit_step=3)
    actual = torch.tensor([-9.0, -0.5, -1.0, -8.0], requires_grad=True)
    loss, metrics = ppo_loss(config, {"log_probs": actual}, data)
    assert metrics["train_rollout/valid_tokens"].aggregate() == 2
    assert metrics["train_rollout/bit_mismatches"].aggregate() == 0
    loss.backward()
    assert torch.equal(actual.grad, torch.tensor([0.0, -0.5, 0.5, 0.0]))
    # The same aliased old/rollout inputs must reject a different actual actor.
    with pytest.raises(AssertionError, match="FP32 bit mismatch"):
        ppo_loss(config, {"log_probs": torch.tensor([-9.0, -0.5, -1.125, -8.0], requires_grad=True)}, data)


def test_native_dsv41_tnd_input_contract(monkeypatch):
    from verl.workers.config import FSDPEngineConfig
    from verl.workers.engine.fsdp.fsdp_turbo_dsv41_impl import FSDPTurboDSV41EngineWithLMHead
    from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead

    engine = object.__new__(FSDPTurboDSV41EngineWithLMHead)
    engine._kv_cp_size = 1
    engine._aligned_bsnd = True
    engine.engine_config = FSDPEngineConfig(dsv41_sfa_layout="TND")
    ids = torch.nested.as_nested_tensor([torch.arange(4), torch.arange(2)], layout=torch.jagged)
    batch = {"input_ids": ids}
    inputs = {"input_ids": ids.values().view(1, -1)}
    monkeypatch.setattr(FSDPTurboEngineWithLMHead, "prepare_model_inputs", lambda self, data: (inputs.copy(), {}))
    result, _ = engine.prepare_model_inputs(batch)
    assert result["sfa_layout"] == "TND"
    assert result["actual_seq_len"].tolist() == [4, 6]
    inputs["input_ids"] = torch.zeros(1, 5, dtype=torch.long)
    with pytest.raises(ValueError, match="packed length"):
        engine.prepare_model_inputs(batch)
    inputs["input_ids"] = torch.zeros(2, 3, dtype=torch.long)
    with pytest.raises(ValueError, match="TND requires packed inputs"):
        engine.prepare_model_inputs(batch)


def test_pretrained_skip_initialization_rejects_random_mode(monkeypatch):
    from verl.workers.config import FSDPEngineConfig
    from verl.workers.engine.fsdp.fsdp_turbo_dsv41_impl import FSDPTurboDSV41EngineWithLMHead

    engine = object.__new__(FSDPTurboDSV41EngineWithLMHead)
    engine._kv_cp_size = 1
    engine._aligned_bsnd = True
    engine.engine_config = FSDPEngineConfig(dsv41_skip_scratch_initialization=True)
    monkeypatch.setenv("VERL_DSV41_RANDOM_INIT", "1")
    with pytest.raises(ValueError, match="complete pretrained checkpoint"):
        engine._build_dsv41_module()


def test_pretrained_coverage_does_not_accept_missing_parameter_defaults(tmp_path):
    from safetensors.torch import save_file

    from verl.workers.engine.fsdp.fsdp_turbo_dsv41_impl import read_dsv41_checkpoint_state_dict

    expected = {"model.norm.weight": ((3,), torch.float32), "model.head.weight": ((2, 3), torch.float32)}
    norm = torch.tensor([0.125, 0.75, 1.25], dtype=torch.bfloat16)
    head = torch.tensor([[0.125, 0.25, 0.5], [-0.125, -0.25, -0.5]], dtype=torch.bfloat16)
    path = tmp_path / "model.safetensors"
    save_file({"norm.weight": norm}, str(path))
    _, report = read_dsv41_checkpoint_state_dict(tmp_path, expected)
    assert report["missing"] == ["model.head.weight"]
    save_file({"norm.weight": norm, "head.weight": head}, str(path))
    state, report = read_dsv41_checkpoint_state_dict(tmp_path, expected)
    assert not report["missing"]
    assert torch.equal(state["model.norm.weight"], norm.float())
    assert torch.equal(state["model.head.weight"], head.float())


@pytest.mark.parametrize("temperature", [1.0, torch.tensor([1.0]), 2.0])
def test_native_raw_scorer_accepts_tensordict_scalar_temperature(monkeypatch, temperature):
    from types import SimpleNamespace

    from tensordict import TensorDict

    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp.fsdp_turbo_dsv41_impl import FSDPTurboDSV41EngineWithLMHead
    from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead

    ids = torch.nested.as_nested_tensor([torch.tensor([0, 1, 2])], layout=torch.jagged)
    batch = TensorDict({"input_ids": ids}, batch_size=[1])
    if isinstance(temperature, torch.Tensor):
        batch["temperature"] = temperature
    else:
        tu.assign_non_tensor(batch, temperature=temperature)
    fallback = torch.tensor([-99.0])
    monkeypatch.setattr(
        FSDPTurboEngineWithLMHead, "prepare_model_outputs", lambda *args: {"log_probs": fallback}
    )
    monkeypatch.setenv("VERL_DSV41_V2_LOGPROBS", "0")
    engine = object.__new__(FSDPTurboDSV41EngineWithLMHead)
    engine._kv_cp_size = 1
    engine._aligned_bsnd = True
    logits = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4).requires_grad_()
    labels = torch.tensor([1, 2, 3])
    result = engine.prepare_model_outputs(
        SimpleNamespace(logits=logits), {"input_ids_rmpad_rolled": labels}, batch, None
    )
    if not isinstance(temperature, torch.Tensor) and temperature == 2.0:
        assert result["log_probs"] is fallback
    else:
        expected = logits[0].log_softmax(-1).gather(-1, labels[:, None]).squeeze(-1)
        assert torch.equal(result["log_probs"].values(), expected)
        result["log_probs"].values().sum().backward()
        assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_request_seeds_survive_worker_chunking_and_separate_siblings():
    from verl.experimental.agent_loop.agent_loop import _trajectory_sampling_seed
    from verl.workers.config import RolloutConfig

    config = RolloutConfig(name="vllm", seed=42, seed_per_request=True)
    logical = {(step, priority): _trajectory_sampling_seed(config.seed, step, priority)
               for step in (1, 2) for priority in range(8)}
    assert len(set(logical.values())) == 16
    for order in ([0, 2, 4, 6, 1, 3, 5, 7], list(reversed(range(8)))):
        observed = {(step, priority): _trajectory_sampling_seed(config.seed, step, priority)
                    for priority in order for step in (2, 1)}
        assert observed == logical
    assert all(0 <= seed < 2**63 for seed in logical.values())


def test_native_policy_support_matches_rollout_and_blocks_placeholder_gradient(monkeypatch):
    from types import SimpleNamespace

    from tensordict import TensorDict

    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp.fsdp_turbo_dsv41_impl import FSDPTurboDSV41EngineWithLMHead
    from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead
    from verl.workers.rollout.utils import get_vision_placeholder_token_ids

    processor = SimpleNamespace(image_token_id=1, video_token_id=3)
    assert get_vision_placeholder_token_ids(processor) == [1, 3]
    ids = torch.nested.as_nested_tensor([torch.tensor([0, 2, 4])], layout=torch.jagged)
    batch = TensorDict({"input_ids": ids}, batch_size=[1])
    tu.assign_non_tensor(batch, temperature=1.0)
    monkeypatch.setenv("VERL_DSV41_V2_LOGPROBS", "0")
    monkeypatch.setattr(FSDPTurboEngineWithLMHead, "prepare_model_outputs", lambda *args: {})
    engine = object.__new__(FSDPTurboDSV41EngineWithLMHead)
    engine._kv_cp_size = 1
    engine._aligned_bsnd = True
    engine.model_config = SimpleNamespace(processor=processor)
    logits = torch.tensor([[[0.1, 4.0, 0.7, 5.0, -0.2],
                            [1.1, 3.0, 0.3, 2.0, -0.4],
                            [-0.1, 6.0, 0.4, 7.0, 1.2]]], requires_grad=True)
    original = logits.detach().clone()
    labels = torch.tensor([2, 4, 0])
    output = SimpleNamespace(logits=logits)
    actual = engine.prepare_model_outputs(output, {"input_ids_rmpad_rolled": labels}, batch, None)
    # Independent reference uses only the allowed vocabulary, rather than the
    # production mask/index_fill path or its custom backward.
    allowed = torch.tensor([0, 2, 4])
    remapped_labels = torch.tensor([1, 2, 0])
    reference_input = original.double().requires_grad_()
    allowed_logits = reference_input[0].index_select(-1, allowed)
    reference = allowed_logits.log_softmax(-1).gather(-1, remapped_labels[:, None]).squeeze(-1)
    assert torch.allclose(actual["log_probs"].values().double(), reference, atol=2e-7, rtol=0)
    upstream = torch.tensor([0.25, -0.5, 0.75])
    (actual["log_probs"].values() * upstream).sum().backward()
    (reference * upstream.double()).sum().backward()
    assert torch.allclose(logits.grad.double(), reference_input.grad, atol=1e-7, rtol=0)
    assert torch.equal(logits.grad[..., [1, 3]], torch.zeros_like(logits.grad[..., [1, 3]]))
    assert torch.equal(logits.detach(), original)
    assert torch.isneginf(output.logits[..., [1, 3]]).all()


@pytest.mark.parametrize("chunked", [False, True])
def test_policy_entropy_with_forbidden_vocabulary_matches_independent_reference(chunked):
    from verl.utils.torch_functional import entropy_from_logits, entropy_from_logits_with_chunking

    values = torch.tensor([[0.2, -torch.inf, 1.1, -torch.inf, -0.7],
                           [2.1, -torch.inf, -0.3, -torch.inf, 0.4],
                           [-0.6, -torch.inf, 0.8, -torch.inf, 1.4]], requires_grad=True)
    actual = entropy_from_logits_with_chunking(values, chunk_size=2) if chunked else entropy_from_logits(values)
    independent = values.detach().double().requires_grad_()
    allowed_logits = independent.index_select(-1, torch.tensor([0, 2, 4]))
    log_probabilities = allowed_logits.log_softmax(-1)
    reference = -(log_probabilities.exp() * log_probabilities).sum(-1)
    assert torch.allclose(actual.double(), reference, atol=2e-7, rtol=2e-6)
    actual.sum().backward()
    reference.sum().backward()
    assert torch.allclose(values.grad.double(), independent.grad, atol=2e-7, rtol=2e-6)
    assert torch.equal(values.grad[:, [1, 3]], torch.zeros_like(values.grad[:, [1, 3]]))


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_policy_entropy_does_not_hide_invalid_distributions(chunked, invalid):
    from verl.utils.torch_functional import entropy_from_logits, entropy_from_logits_with_chunking

    values = torch.full((2, 3), invalid)
    actual = entropy_from_logits_with_chunking(values, chunk_size=1) if chunked else entropy_from_logits(values)
    assert torch.isnan(actual).all()
