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
world = int(os.environ["DSV41_WORLD_SIZE"])
questions = int(os.environ.get("TRAIN_BSZ", "12"))
checks = {
    "input/output": (cfg.data.max_prompt_length, cfg.data.max_response_length) == (1024, int(os.environ["MAX_RESPONSE_LEN"]))
                    and cfg.trainer.nnodes * cfg.trainer.n_gpus_per_node == world,
    "batch": (cfg.data.train_batch_size, rollout.n, actor.ppo_mini_batch_size, actor.ppo_epochs) == (questions, 8, questions, 1)
             and questions in (2, 12),
    "rollout": (rollout.tensor_model_parallel_size, rollout.data_parallel_size, rollout.expert_parallel_size) == (1, world, world),
    "actor": (parallel.tensor_parallel_size, parallel.fully_shard_parallel_size, parallel.expert_parallel_size,
              parallel.kv_allgather_parallel_size) == (1, world, world, 4),
    "layout": actor.fsdp_config.turbo_config.data.sfa_layout == "BSND",
    "audit": all(bool(actor.policy_loss.get(k, False)) == (os.environ["DSV41_ARM"] == "verify")
                 for k in ("train_rollout_logprob_strict", "train_rollout_logprob_audit")),
    "seed": bool(rollout.get("seed_per_request", False)) == ((os.environ["DSV41_ARM"] in ("verify", "timing") or os.environ.get("RACK09_MODULE") == "sampling")),
    "scores": rollout.calculate_log_probs and rollout.logprobs_mode == "raw_logprobs" and rollout.ignore_eos == (os.environ.get("DSV41_RESPONSE_POLICY", "fixed") == "fixed"),
    "online": cfg.algorithm.adv_estimator == "grpo" and cfg.algorithm.rollout_correction.bypass_mode
              and rollout.do_sample and rollout.temperature == 1 and cfg.trainer.use_v1,
}
new = os.environ["PROFILE"] == "aligned"
checks["fixed"] = (questions == 12 and rollout.ignore_eos and cfg.trainer.total_training_steps == 4
                   and cfg.trainer.save_freq == -1 and actor.ppo_micro_batch_size_per_gpu == 1
                   and not cfg.actor_rollout_ref.model.use_remove_padding and not actor.calculate_entropy)
checks["score"] = (os.environ["MY_ENV_DSV41_CHUNKED_LOGPROB"] == str(int(os.environ["PROFILE"] != "control"))
                   and os.environ["MY_ENV_DSV41_CP_GATHER_OUTPUT"] == "0")
checks["offload"] = all(bool(actor.fsdp_config[k]) == (not new)
                        for k in ("offload_policy", "param_offload", "optimizer_offload"))
if new:
    checks["1203"] = (actor.optim.optimizer == "AdamWSwapSafe"
                      and actor.optim.optimizer_impl == "verl.utils.dsv41_swap_optim"
                      and rollout.engine_kwargs.vllm.kv_cache_memory_bytes == int(os.environ["MY_ENV_DSV41_KV_CACHE_BYTES"])
                      and parallel.ep_plan.dispatcher == "chunkmoe" and parallel.ep_plan.moe_num_chunks == 1
                      and not parallel.ep_plan.chunk_moe_recompute and os.environ["MY_ENV_DSV41_SWAP_BLOCK_INPUT"] == "1"
                      and list(actor.fsdp_config.turbo_config.memory.recompute_plan) == ["model.layers.{*}"])
v = cfg.trainer.v1
ref = cfg.actor_rollout_ref.ref.fsdp_config
checks["ref"] = (ref.fsdp_size == 4 and ref.dsv41_sfa_layout == "BSND" and
    ref.turbo_config.distributed.kv_allgather_parallel_size == 4 and ref.turbo_config.distributed.expert_parallel_size == 4)
checks["async"] = (cfg.transfer_queue.enable and rollout.max_model_len == 3072 and v.trainer_mode == "sync" and v.colocate_async.num_warmup_batches == 0
    and v.sampler.max_off_policy_threshold == 1 and v.sampler.max_off_policy_strategy == "drop"
    and world == 4 and cfg.trainer.nnodes == 1 and cfg.trainer.n_gpus_per_node == 4
    and cfg.data.max_response_length == 2048 and actor.use_kl_loss and actor.kl_loss_coef == .001
    and actor.optim.lr == 5e-6 and cfg.trainer.test_freq == -1 and not cfg.trainer.val_before_train
    and cfg.data.train_files == os.environ["TRAIN_FILE"] and os.environ["VERL_DSV41_ASYNC_AUDIT"]=="1")
failed = [name for name, ok in checks.items() if not ok]
if failed:
    raise ValueError(f"Invalid strict launch configuration: {failed}")
print(OmegaConf.to_yaml(cfg, resolve=False))
