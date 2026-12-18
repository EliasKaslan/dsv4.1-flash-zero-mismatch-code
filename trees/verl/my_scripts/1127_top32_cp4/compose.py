"""Compose the original GRPO launcher's actual arguments without importing Ray or torch_npu."""
import os
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

root = Path(os.environ["WORKING_DIR"])
with initialize_config_dir(config_dir=str(root / "verl/trainer/config"), version_base=None):
    cfg = compose(config_name="ppo_trainer", overrides=sys.argv[1:])

actor = cfg.actor_rollout_ref.actor
rollout = cfg.actor_rollout_ref.rollout
parallel = actor.fsdp_config.turbo_config.distributed
world = int(os.environ.get("NDEVICES_PER_NODE", "8"))
questions = int(os.environ.get("TRAIN_BSZ", "12"))
checks = {
    "input/output": (cfg.data.max_prompt_length, cfg.data.max_response_length) == (1024, 2048),
    "batch": (cfg.data.train_batch_size, rollout.n, actor.ppo_mini_batch_size, actor.ppo_epochs) == (questions, 8, questions, 1)
             and questions in (2, 12),
    "rollout": (rollout.tensor_model_parallel_size, rollout.data_parallel_size, rollout.expert_parallel_size) == (1, world, world),
    "actor": (parallel.tensor_parallel_size, parallel.fully_shard_parallel_size, parallel.expert_parallel_size,
              parallel.kv_allgather_parallel_size) == (1, world, world, 4),
    "layout": actor.fsdp_config.turbo_config.data.sfa_layout == "BSND",
    "audit": all(bool(actor.policy_loss.get(k, False)) == (os.environ["DSV41_ARM"] == "verify")
                 for k in ("train_rollout_logprob_strict", "train_rollout_logprob_audit")),
    "seed": bool(rollout.get("seed_per_request", False)) == (os.environ["DSV41_ARM"] in ("verify", "timing")),
    "scores": rollout.calculate_log_probs and rollout.logprobs_mode == "raw_logprobs" and rollout.ignore_eos == (os.environ.get("DSV41_RESPONSE_POLICY", "fixed") == "fixed"),
    "online": cfg.algorithm.adv_estimator == "grpo" and cfg.algorithm.rollout_correction.bypass_mode
              and rollout.do_sample and rollout.temperature == 1 and not cfg.trainer.use_v1,
}
failed = [name for name, ok in checks.items() if not ok]
if failed:
    raise ValueError(f"Invalid strict launch configuration: {failed}")
print(OmegaConf.to_yaml(cfg, resolve=False))
