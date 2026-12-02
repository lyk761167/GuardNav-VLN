#!/usr/bin/env bash
# GuardNav v5 — warm-start fine-tune from v4 iter22000 with frozen CLIP-based
# VLM evidence enabled (Path B).
#
# Differences vs v4 fine-tune:
#   * IL.use_vlm_evidence True   --> 5 VLM slots are now real CLIP cos-sim
#                                    signals, not topology proxies / zeros.
#   * 2-card DDP on GPU 2,3 (GPU 4-7 currently held by someone else's job).
#   * lr 7e-6 (~v4's 5e-6 * sqrt(2)) to compensate for halved global batch.
#   * iters 27000 (22000 + 5000) -- can early-stop via best-ckpt picking.
#   * Save every 500 iters so B7 can sweep checkpoints.
#
# Memory: each GPU previously took ~9.6 GB at NUM_ENVIRONMENTS=1; CLIP
# encode_text adds <100 MB. We have 49 GB on each so plenty of headroom.

set -euo pipefail

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2,3}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 GLOG_minloglevel=2 MAGNUM_LOG=quiet

EXP="etp_guardnav_v5_vlm"
WARM_CKPT="data/logs/checkpoints/etp_guardnav_v4_noleak/ckpt.iter22000.pth"
CFG="run_r2r/iter_train.yaml"

mkdir -p outputs

python -m torch.distributed.launch \
  --nproc_per_node=2 --master_port 29572 \
  run.py \
    --exp_name "${EXP}" \
    --run-type train \
    --exp-config "${CFG}" \
    GPU_NUMBERS 2 \
    SIMULATOR_GPU_IDS [0,1] \
    TORCH_GPU_IDS [0,1] \
    NUM_ENVIRONMENTS 2 \
    IL.batch_size 2 \
    IL.iters 27000 \
    IL.log_every 500 \
    IL.lr 7e-6 \
    IL.load_from_ckpt True \
    IL.is_requeue False \
    IL.ckpt_to_load "${WARM_CKPT}" \
    IL.use_vlm_evidence True \
    TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING True \
  2>&1 | tee "outputs/${EXP}.log"

echo "FINETUNE DONE: ${EXP}"
