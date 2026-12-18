#!/usr/bin/env bash
# Usage: bash run.sh --config ... (CPU only), or bash run.sh --run ... (allocated hardware only).
set -euo pipefail
case "${1:-}" in --config|--run) mode=$1 ;; *) echo 'Choose --config or --run' >&2; exit 2 ;; esac
: "${RUN_DIR:?Set a new absolute output directory}" "${MODEL_PATH:?Set the BF16 checkpoint directory}"
: "${FIXED_DATA_DIR:?Set the directory with catalog.json and countbenchqa_lite_train.parquet}"
[[ $RUN_DIR = /* && $MODEL_PATH = /* && $FIXED_DATA_DIR = /* ]] || { echo 'Absolute paths required' >&2; exit 2; }
export STEPS=${STEPS:-4}
[[ $STEPS =~ ^[1-9][0-9]*$ && $STEPS -ge 2 ]] || { echo 'At least two complete steps required' >&2; exit 2; }
root=$(cd "$(dirname "$0")/../.." && pwd)
driver="$root/my_scripts/1127_top32_cp4"
export DSV41_ARM=${DSV41_ARM:-verify}
case "$DSV41_ARM" in
    verify|timing) ;;
    native|native-a5) : "${NATIVE_VERL_ROOT:?Provide the 1127 verl checkout}"; root=$NATIVE_VERL_ROOT ;;
    *) echo "Expected verify, timing, native, or native-a5 arm" >&2; exit 2 ;;
esac
export WORKING_DIR="$root" DEVICE=npu NNODES=1 NDEVICES_PER_NODE=${NDEVICES_PER_NODE:-8}
case "$NDEVICES_PER_NODE" in 4|8) ;; *) echo "Expected 4 or 8 devices for CP4" >&2; exit 2 ;; esac
: "${DSV41_VARIANT:=top32}"
# Set from the *container-visible logical IDs*, after restricting physical device nodes.
if [[ $NDEVICES_PER_NODE == 4 ]]; then
    : "${ASCEND_RT_VISIBLE_DEVICES:?Provide the four logical IDs of the assigned cards}"
    [[ $ASCEND_RT_VISIBLE_DEVICES =~ ^[0-9]+(,[0-9]+){3}$ ]] || { echo "Expected four visible IDs" >&2; exit 2; }
fi
export RAY_TASK_MAX_RETRIES=0
export GEN_TP=1 GEN_DP=$NDEVICES_PER_NODE GEN_EP=$NDEVICES_PER_NODE TP_SIZE=1 FSDP_SIZE=$NDEVICES_PER_NODE EP_SIZE=$NDEVICES_PER_NODE EFSDP_SIZE=1 CP_SIZE=4
export MAX_PROMPT_LEN=1024 MAX_RESPONSE_LEN=2048 TRAIN_BSZ=${TRAIN_BSZ:-12} SAMPLE_N=8 USE_KL=0 LR=1e-6
export DSV41_RESPONSE_POLICY=${DSV41_RESPONSE_POLICY:-fixed}
case "$DSV41_RESPONSE_POLICY" in
    fixed) ignore_eos=true ;;
    natural)
        [[ $TRAIN_BSZ == 12 && $STEPS == 4 && $DSV41_ARM != verify ]] || { echo "Natural timing requires four steps of twelve questions" >&2; exit 2; }
        ignore_eos=false ;;
    *) echo "Unknown response policy" >&2; exit 2 ;;
esac
export TOKENIZER_PATH="$MODEL_PATH" TRAIN_FILE="$FIXED_DATA_DIR/countbenchqa_lite_train.parquet"
export TEST_FILE="$TRAIN_FILE" VERL_DSV41_FIXED_CATALOG="$FIXED_DATA_DIR/catalog.json"
export VERL_DSV41_RUN_DIR="$RUN_DIR" VERL_FILE_LOGGER_PATH="$RUN_DIR/metrics.jsonl"
export VERL_DSV41_UPDATE_AUDIT_DIR="$RUN_DIR/updates" VERL_DSV41_SYNC_AUDIT_DIR="$RUN_DIR/sync"
export VERL_LOG_DIR="$RUN_DIR/logs" CKPTS_DIR="$RUN_DIR/checkpoints"
export VERL_DSV41_VISION=1 VERL_DSV41_VISION_FREEZE=1 VERL_DSV41_RANDOM_INIT=0
export VERL_DSV41_DIRECT_SHARD_LOAD=1 VERL_DSV41_LOCAL_EXPERT_EXPORT=1 LOCAL_EXPERT_EXPORT=1
export VERL_DSV41_EXPLICIT_COMPUTE_DTYPES=1 VERL_DSV41_V2_LOGPROBS=1 VERL_DSV41_CP_LOCAL_SCORES=1
export VERL_DSV41_MAX_BATCH_SIZE=1 VERL_DSV41_MAX_SEQ_LEN=3072 MY_ENV_DSV41_RL_SFA_LAYOUT=BSND
# 1127 can gather backbone outputs before the LM head; this recipe scores on each CP stripe.
export MY_ENV_DSV41_CP_GATHER_OUTPUT=0 MY_ENV_DSV41_CP_PAD_MULTIPLE=1
export FSDP_TURBO_VISION_BATCH_INVARIANT=1 FSDP_TURBO_MHC_BATCH_INVARIANT=1
export MY_ENV_DSV41_OPS_BACKEND='{"mhc_pre_sinkhorn_premix":"ascendc","mhc_post":"ascendc"}'
export MY_ENV_TRAIN_SPARSE_FLASH_ATTN=1 MY_ENV_TRAIN_FUSED_VISION_ATTN=1
export MY_ENV_TRAIN_FUSED_LIGHTNING_INDEXER=0 MY_ENV_TRAIN_FUSED_CLIPPED_SWIGLU=0
export MY_ENV_TRAIN_TRITON_INPLACE_ROPE=0 MY_ENV_TRAIN_FUSED_COMPRESSOR=0
export VLLM_BATCH_INVARIANT=1 VERL_DSV41_ALIGN_NOBI=0 HCCL_DETERMINISTIC=true VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ASCEND_DSV41_BF16_CACHE=1 VLLM_ASCEND_DSV41_TRAINING_INDEXER=1 VLLM_ASCEND_DSV41_TRAINING_VISION=1
export VLLM_ASCEND_DSV41_TRAINING_MOE_COMBINE=1 VLLM_ASCEND_DSV41_ROUNDED_ROUTER_INPUT=1
export VLLM_ASCEND_DSV41_TRAINING_MHC=1 VLLM_ASCEND_DSV41_MHC_NATIVE_PRE_ROWS=1 VLLM_ASCEND_DSV41_MHC_NATIVE_POST_ROWS=1
export VLLM_ASCEND_DSV41_TRAINING_ROPE=1 VLLM_ASCEND_DSV41_TRAINING_ENGRAM=1
export VLLM_ASCEND_DSV41_FUSED_TRAINING_ROPE=${VLLM_ASCEND_DSV41_FUSED_TRAINING_ROPE:-0}
export MY_ENV_DSV41_GRAPH_MODE=1 MY_ENV_DSV41_CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,16]'
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.5} FREE_CACHE_ENGINE=${FREE_CACHE_ENGINE:-False} ENABLE_SLEEP_MODE=${ENABLE_SLEEP_MODE:-false}
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$(dirname "$RUN_DIR")"
mkdir "$RUN_DIR"
cd "$RUN_DIR"
actor=actor_rollout_ref.actor
rollout=actor_rollout_ref.rollout
overrides=(
    "$actor.fsdp_config.fsdp_size=$NDEVICES_PER_NODE" "++$actor.fsdp_config.turbo_config.data.sfa_layout=BSND"
    "$actor.ppo_epochs=1" algorithm.rollout_correction.bypass_mode=true
    "$rollout.ignore_eos=$ignore_eos" "$rollout.do_sample=true" "$rollout.seed=42"
    "$rollout.temperature=1.0" "$rollout.top_p=1.0" "$rollout.top_k=-1" "$rollout.calculate_log_probs=true"
    "$rollout.logprobs_mode=raw_logprobs" "$rollout.max_num_seqs=16" "$rollout.max_num_batched_tokens=2048"
    "++$rollout.enable_sleep_mode=$ENABLE_SLEEP_MODE" "++$rollout.engine_kwargs.vllm.tokenizer_mode=deepseek_v41"
    "++$rollout.engine_kwargs.vllm.block_size=128" "++$rollout.engine_kwargs.vllm.swa_bounded_replay=false"
    "++$rollout.engine_kwargs.vllm.async_scheduling=true"
    "++$rollout.engine_kwargs.vllm.additional_config.ascend_compilation_config.enable_npugraph_ex=false"
    "++$rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0"
    # Let the hardware choose the MC2 algorithm. On A5, the V4 combine op
    # rejects the literal "fullmesh" and the plugin rejects "fullmesh_v2".
    "++$rollout.engine_kwargs.vllm.additional_config.mc2_comm_alg=''"
    actor_rollout_ref.model.trust_remote_code=true data.return_raw_chat=true
    trainer.device=npu trainer.use_v1=false trainer.v1.sampler.sync_refill_failed_groups=false trainer.resume_mode=disable
    "trainer.logger=[console,file]" "trainer.total_training_steps=$STEPS"
    "++ray_kwargs.ray_init.address=local"
)
if [[ $DSV41_VARIANT == full-expert-reduced && $NDEVICES_PER_NODE == 4 ]]; then
    # 2 GiB covers the 16 concurrent 3,072-token requests per rank on L4.
    overrides+=("++$rollout.engine_kwargs.vllm.kv_cache_memory_bytes=2147483648")
fi
catalog=$VERL_DSV41_FIXED_CATALOG
if [[ $DSV41_ARM != verify ]]; then
    # Time the native and aligned policies with identical evidence overhead.
    unset VERL_DSV41_FIXED_CATALOG VERL_DSV41_SYNC_AUDIT_DIR VERL_DSV41_UPDATE_AUDIT_DIR
fi
if [[ $DSV41_ARM == native || $DSV41_ARM == native-a5 ]]; then
    unset VLLM_ASCEND_DSV41_BF16_CACHE VLLM_ASCEND_DSV41_TRAINING_INDEXER VLLM_ASCEND_DSV41_TRAINING_VISION
    unset VLLM_ASCEND_DSV41_TRAINING_ROPE VLLM_ASCEND_DSV41_TRAINING_ENGRAM VLLM_ASCEND_DSV41_TRAINING_MHC
    unset VLLM_ASCEND_DSV41_MHC_NATIVE_PRE_ROWS VLLM_ASCEND_DSV41_MHC_NATIVE_POST_ROWS VLLM_ASCEND_DSV41_FUSED_TRAINING_ROPE
    unset VLLM_ASCEND_DSV41_TRAINING_MOE_COMBINE VLLM_ASCEND_DSV41_ROUNDED_ROUTER_INPUT
    unset FSDP_TURBO_VISION_BATCH_INVARIANT FSDP_TURBO_MHC_BATCH_INVARIANT HCCL_DETERMINISTIC
    unset VERL_DSV41_V2_LOGPROBS VERL_DSV41_CP_LOCAL_SCORES VERL_DSV41_EXPLICIT_COMPUTE_DTYPES
    unset MY_ENV_DSV41_OPS_BACKEND
    export MY_ENV_DSV41_CP_GATHER_OUTPUT=1 MY_ENV_DSV41_CP_KEEP_TRAIN_MODE=1
    export MY_ENV_TRAIN_FUSED_CLIPPED_SWIGLU=1
    export PYTHONPATH="$driver:$PYTHONPATH"
    overrides+=("++$rollout.engine_kwargs.vllm.worker_cls=native_worker.ObservedNativeWorker")
else
    # Child parameters used directly by a parent (image markers and grouped
    # output projections) must unshard on the parent's forward boundary.
    plan="$actor.fsdp_config.turbo_config.distributed.fsdp_plan"
    overrides+=("++$plan.fsdp_implementation=custom" "++$plan.hook_modules=['model.layers.{*}','']"
                "++$plan.param_dtype=null"
                "$actor.fsdp_config.dsv41_sfa_layout=BSND" "$actor.fsdp_config.dsv41_skip_scratch_initialization=true"
                "$rollout.agent.default_agent_loop=single_turn_agent" "$rollout.seed_per_request=true"
                "++$rollout.engine_kwargs.vllm.worker_cls=verl.workers.rollout.vllm_rollout.dsv41_worker.Level3NPUWorker")
    if [[ $DSV41_VARIANT == top32 ]]; then
        overrides+=("++$rollout.engine_kwargs.vllm.additional_config.multistream_overlap_shared_expert=true")
    fi
    if [[ $DSV41_ARM == verify ]]; then
        overrides+=("$actor.policy_loss.train_rollout_logprob_audit=true" "$actor.policy_loss.train_rollout_logprob_strict=true"
                    "$actor.policy_loss.train_rollout_logprob_dump_dir=$RUN_DIR/raw")
    fi
fi
base="$root/examples/grpo_trainer/run_deepseek_v41_top64_grpo_fsdp_turbo_npu.sh"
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
if [[ $mode == --config ]]; then echo "$RUN_DIR/config.yaml"; exit 0; fi
python3 "$driver/sources.py" > "$RUN_DIR/sources.json"
audit="$driver/../../verl/utils/debug/dsv41_fixed_run.py"
python3 "$audit" preflight "$MODEL_PATH" "$TRAIN_FILE" "$catalog" \
    --variant "$DSV41_VARIANT" --world "$NDEVICES_PER_NODE" --questions "$TRAIN_BSZ" --response-policy "$DSV41_RESPONSE_POLICY" > "$RUN_DIR/contract.json"
VERL_DSV41_AUDIT_LAYERS=$(python3 -c 'import json,sys; print(",".join(map(str,json.load(open(sys.argv[1]))["sample_layers"])))' "$RUN_DIR/contract.json")
export VERL_DSV41_AUDIT_LAYERS
bash "$base" "${overrides[@]}" > "$RUN_DIR/launch.log" 2>&1
if [[ $DSV41_ARM == verify ]]; then
    python3 "$audit" verify "$RUN_DIR" "$STEPS" | tee "$RUN_DIR/verification.json"
else
    python3 "$driver/timing.py" "$RUN_DIR" "$STEPS" "$DSV41_ARM" | tee "$RUN_DIR/timing.json"
fi
