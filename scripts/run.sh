#!/usr/bin/env bash
set -euo pipefail
tier=${1:?single}
mode=${2:?config, check or run}
[[ "$tier" == single ]] || exit 2
driver=$(cd "$(dirname "$0")" && pwd)
: "${RUN_DIR:?Set a new absolute output directory}"
[[ $RUN_DIR = /* ]] || exit 2
export RUN_DIR
trees=${TREES:-"$driver/../trees"}
export VERL_ROOT=${VERL_ROOT:-$trees/verl} FSDP_ROOT=${FSDP_ROOT:-$trees/FSDPTurbo}
export ASCEND_ROOT=${ASCEND_ROOT:-$trees/vllm-ascend} VLLM_ROOT=${VLLM_ROOT:-$trees/vllm}
if [[ $mode != config ]];then
 [[ ( "$mode" == run || "$mode" == check ) && "${DSV41_ALLOCATED:-}" == yes ]] || exit 2
 python3 "$driver/check_release.py" >&2
 set +u
 source "${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
 set -u
 export PATH="/usr/local/python3.12.16/bin:$PATH"
 export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"
 export ASCEND_CUSTOM_OPP_PATH="$ASCEND_ROOT/vllm_ascend/_cann_ops_custom/vendors/custom_transformer:/usr/local/python3.12.16/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer:${MHC_OPP:-/work/src/cann_mhc_5120/vendors/codex_mhc_transformer}:/usr/local/Ascend/cann-9.2.1/opp/vendors/batch_invariant${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
 : "${NIC:?Set NIC to the data interface}"
 export HCCL_SOCKET_IFNAME="$NIC" GLOO_SOCKET_IFNAME="$NIC" TP_SOCKET_IFNAME="$NIC"
 ip=$(python3 -c 'import os,socket,psutil; print(next(a.address for a in psutil.net_if_addrs()[os.environ["HCCL_SOCKET_IFNAME"]] if a.family==socket.AF_INET))')
 export HCCL_IF_IP="$ip" RAY_NODE_IP_ADDRESS="$ip" VLLM_HOST_IP="$ip"
 cache=${CACHE_ROOT:-/work/cache/1203}
 export HF_HOME="$cache/huggingface" TRITON_CACHE_DIR="$cache/triton" TORCH_EXTENSIONS_DIR="$cache/torch_extensions" VLLM_CACHE_ROOT="$cache/vllm" TMPDIR="$cache/tmp"
 mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$VLLM_CACHE_ROOT" "$TMPDIR"
 export VLLM_ENGINE_READY_TIMEOUT_S=9000 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7500
 ulimit -n 1048576 2>/dev/null || true
fi
source "$driver/env.sh"
case "$mode" in
 check) python3 "$driver/sources.py"; exec python3 "$driver/audit.py" preflight "$MODEL_PATH" "$TRAIN_FILE" "$VERL_DSV41_FIXED_CATALOG" --variant "$DSV41_VARIANT" --world "$DSV41_WORLD_SIZE" --questions 12 --response-policy fixed ;;
 config|run) ;;
 *) exit 2 ;;
esac
mkdir -p "$(dirname "$RUN_DIR")"
mkdir "$RUN_DIR"
cd "$RUN_DIR"
ignore_eos=true
actor=actor_rollout_ref.actor
rollout=actor_rollout_ref.rollout
runtime_dir="${CACHE_ROOT:-/work/cache}/ascend-runtime/$(basename "$RUN_DIR")"
overrides=(
    "++$rollout.engine_kwargs.vllm.additional_config.runtime_config_path=$runtime_dir/config/runtime_config.json"
    "++$rollout.engine_kwargs.vllm.additional_config.runtime_report_dir=$runtime_dir/report"
    "++$rollout.engine_kwargs.vllm.additional_config.runtime_dump_dir=$runtime_dir/dump"
    "$actor.fsdp_config.fsdp_size=$DSV41_WORLD_SIZE" "++$actor.fsdp_config.turbo_config.data.sfa_layout=BSND"
    "$actor.ppo_epochs=1" algorithm.rollout_correction.bypass_mode=true
    "$rollout.ignore_eos=$ignore_eos" "$rollout.do_sample=true" "$rollout.seed=42"
    "$rollout.temperature=1.0" "$rollout.top_p=1.0" "$rollout.top_k=-1" "$rollout.calculate_log_probs=true"
    "$rollout.logprobs_mode=raw_logprobs" "$rollout.max_num_seqs=32" "$rollout.max_num_batched_tokens=2048"
    "++$rollout.enable_sleep_mode=$ENABLE_SLEEP_MODE" "++$rollout.engine_kwargs.vllm.tokenizer_mode=deepseek_v41"
    "++$rollout.engine_kwargs.vllm.block_size=128" "++$rollout.engine_kwargs.vllm.swa_bounded_replay=false"
    "++$rollout.engine_kwargs.vllm.async_scheduling=true"
    "++$rollout.engine_kwargs.vllm.additional_config.ascend_compilation_config.enable_npugraph_ex=false"
    "++$rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0"
    # Let the hardware choose the MC2 algorithm. On A5, the V4 combine op
    # rejects the literal "fullmesh" and the plugin rejects "fullmesh_v2".
    "++$rollout.engine_kwargs.vllm.additional_config.mc2_comm_alg=''"
    actor_rollout_ref.model.trust_remote_code=true data.return_raw_chat=true
    trainer.device=npu transfer_queue.enable=true trainer.use_v1=true trainer.v1.trainer_mode=sync
    trainer.v1.colocate_async.num_warmup_batches=0
    trainer.v1.sampler.max_off_policy_threshold=1 trainer.v1.sampler.max_off_policy_strategy=drop
    trainer.val_before_train=false trainer.test_freq=-1 trainer.v1.sampler.sync_refill_failed_groups=false trainer.resume_mode=disable
    "trainer.logger=[console,file]" "trainer.total_training_steps=$STEPS"
    "++ray_kwargs.ray_init.address=${RAY_ADDRESS:-local}"
    "++ray_kwargs.ray_init.object_spilling_directory=/work/ray-spill"
)
if [[ $DSV41_VARIANT == top32 ]]; then
    # Forward the audited single-node runtime settings to Ray workers.
    overrides+=("++ray_kwargs.ray_init.runtime_env.env_vars.VERL_DSV41_ASYNC_AUDIT='1'"
                "++ray_kwargs.ray_init.runtime_env.env_vars.NDEVICES_PER_NODE='$DSV41_WORLD_SIZE'"
                "++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH='$PYTHONPATH'"
                "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_DSV41_RUN_DIR='$RUN_DIR'"
                "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_DSV41_SYNC_AUDIT_DIR='$VERL_DSV41_SYNC_AUDIT_DIR'"
                "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_DSV41_UPDATE_AUDIT_DIR='$VERL_DSV41_UPDATE_AUDIT_DIR'"
                "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH='$VERL_FILE_LOGGER_PATH'")
fi
# Child parameters used directly by a parent (image markers and grouped
# output projections) must unshard on the parent's forward boundary.
plan="$actor.fsdp_config.turbo_config.distributed.fsdp_plan"
overrides+=("++$plan.fsdp_implementation=custom" "++$plan.hook_modules=['model.embed','model.layers.{*}','model.head','']"
            "++$plan.param_dtype=null"
            "$actor.fsdp_config.dsv41_sfa_layout=BSND" "$actor.fsdp_config.dsv41_skip_scratch_initialization=true"
            "$rollout.agent.default_agent_loop=single_turn_agent" "$rollout.seed_per_request=true"
            "++$rollout.engine_kwargs.vllm.worker_cls=rack09_worker.Level3NPUWorker")
if [[ $DSV41_VARIANT == top32 || $DSV41_VARIANT == full-expert-reduced ]]; then
    overrides+=("++$rollout.engine_kwargs.vllm.additional_config.multistream_overlap_shared_expert=true")
fi
if [[ $DSV41_ARM == verify ]]; then
    overrides+=("$actor.policy_loss.train_rollout_logprob_audit=true" "$actor.policy_loss.train_rollout_logprob_strict=true"
                "$actor.policy_loss.train_rollout_logprob_dump_dir=$RUN_DIR/raw")
fi
overrides+=("trainer.save_freq=-1" "++$actor.fsdp_config.use_torch_compile=False")
if [[ $PROFILE == aligned ]];then
 turbo="$actor.fsdp_config.turbo_config"
 overrides+=(
   '++actor_rollout_ref.actor.fsdp_config.turbo_config.memory.recompute_plan=["model.layers.{*}"]'
   "++$turbo.distributed.ep_plan.dispatcher=chunkmoe"
   "++$turbo.distributed.ep_plan.moe_num_chunks=1"
   "++$turbo.distributed.ep_plan.chunk_moe_recompute=false"
   "$actor.fsdp_config.offload_policy=False" "$actor.fsdp_config.param_offload=False"
   "$actor.fsdp_config.optimizer_offload=False" "$actor.optim.optimizer_impl=verl.utils.dsv41_swap_optim"
   "$actor.optim.optimizer=AdamWSwapSafe")
fi
ref=actor_rollout_ref.ref.fsdp_config
overrides+=(
  "$ref.fsdp_size=4" "$ref.dsv41_sfa_layout=BSND" "$ref.dsv41_skip_scratch_initialization=true"
  "++$ref.turbo_config.data.sfa_layout=BSND" "++$ref.turbo_config.distributed.kv_allgather_parallel_size=4"
  "++$ref.turbo_config.distributed.fsdp_plan.fsdp_implementation=custom"
  "++$ref.turbo_config.distributed.fsdp_plan.hook_modules=['model.layers.{*}','']"
  "++$ref.turbo_config.distributed.fsdp_plan.param_dtype=null"
  "++$ref.turbo_config.distributed.ep_plan.dispatcher=chunkmoe"
  "++$ref.turbo_config.distributed.ep_plan.moe_num_chunks=1"
  "++$ref.turbo_config.distributed.ep_plan.chunk_moe_recompute=false"
  "++ray_kwargs.ray_init.runtime_env.env_vars.MY_ENV_DSV41_CP_KEEP_TRAIN_MODE='1'"
)
printf '%s\n' "$PROFILE" > profile.txt
env | grep -E '^(MY_ENV_DSV41_|MY_ENV_TRAIN_|VERL_DSV41_|VLLM_ASCEND_DSV41_|DSV41_|PROFILE=|CP_SIZE=|GEN_|FSDP_SIZE=|EP_SIZE=)' | sort > recipe.env
base="$VERL_ROOT/examples/grpo_trainer/run_deepseek_v41_top64_grpo_fsdp_turbo_npu.sh"
# Intercept just the trainer invocation in this subshell. The original shell script
# still expands all of its production overrides. Neither Ray nor torch is imported.
(
    export DSV41_COMPOSER="$driver/compose.py"
    function python3() {
        if [[ $1 == -m && $2 == verl.trainer.main_ppo ]]; then
            shift 2
            command python3 "$DSV41_COMPOSER" "$@" > "$RUN_DIR/config.yaml"
        else
            command python3 "$@"
        fi
    }
    export -f python3
    bash "$base" "${overrides[@]}"
) > "$RUN_DIR/compose.log" 2>&1 || { tail -n 18 "$RUN_DIR/compose.log" >&2; exit 1; }

test -s config.yaml
if [[ $mode == config ]];then echo "$RUN_DIR/config.yaml";exit 0;fi
python3 "$driver/sources.py" --cluster > sources.json
python3 "$driver/audit.py" preflight "$MODEL_PATH" "$TRAIN_FILE" "$VERL_DSV41_FIXED_CATALOG" --variant "$DSV41_VARIANT" --world "$DSV41_WORLD_SIZE" --questions 12 --response-policy fixed --receipt "$RUN_DIR/contract.json"
bash "$base" "${overrides[@]}" > launch.log 2>&1
python3 "$driver/audit.py" verify "$RUN_DIR" "$STEPS" > verification.tmp
mv verification.tmp verification.json
cat verification.json
