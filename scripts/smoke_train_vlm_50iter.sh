#!/usr/bin/env bash
# B5 — single-GPU smoke test of the Path-B VLM evidence wiring.
# Goals:
#   1. Verify CLIP encode_text + per-step compute_evidence don't crash.
#   2. Confirm loss is finite and roughly within v4 ballpark.
#   3. Measure per-iter wall time (CLIP text encode is per-rollout, image side
#      is free since it's already cached in obs['pano_rgb']).
#
# 50 iters is enough to exercise: text-cache cold/hot path, all 12 step
# counts, env pause/resume, fp32 forward + bf16 autocast, evidence shape
# check (assert in vlm_evidence.py), loss backward.
#
# - Single GPU (uses device 4 by default; override via CUDA_VISIBLE_DEVICES).
# - Warm-start from the same iter22000 v4 ckpt we plan to fine-tune from in
#   B6, so we test the realistic distribution.
# - Output goes to outputs/${EXP}.log so we can tail it.

set -euo pipefail

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 GLOG_minloglevel=2 MAGNUM_LOG=quiet

EXP="etp_guardnav_v5_vlm_smoke"
WARM_CKPT="data/logs/checkpoints/etp_guardnav_v4_noleak/ckpt.iter22000.pth"
CFG="run_r2r/iter_train.yaml"

mkdir -p outputs

python \
  run.py \
    --exp_name "${EXP}" \
    --run-type train \
    --exp-config "${CFG}" \
    GPU_NUMBERS 1 \
    SIMULATOR_GPU_IDS [0] \
    TORCH_GPU_IDS [0] \
    NUM_ENVIRONMENTS 1 \
    IL.batch_size 1 \
    IL.iters 22020 \
    IL.log_every 10 \
    IL.lr 5e-6 \
    IL.load_from_ckpt True \
    IL.is_requeue False \
    IL.ckpt_to_load "${WARM_CKPT}" \
    IL.use_vlm_evidence True \
    TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING True \
  2>&1 | tee "outputs/${EXP}.log"

echo "SMOKE DONE: ${EXP}"
