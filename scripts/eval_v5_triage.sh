#!/usr/bin/env bash
# B7 triage — sweep 3 candidate v5 VLM ckpts on val_unseen (subset 300 eps)
# to find the strongest one BEFORE the full 6-split run.
#
# CRITICAL: must pass IL.use_vlm_evidence True so eval matches what the model
# was fine-tuned with. Otherwise the 5 VLM evidence slots default to v4
# topology proxies and the v5-trained adapter sees an OOD distribution.

set -euo pipefail

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 GLOG_minloglevel=2 MAGNUM_LOG=quiet

CFG="run_r2r/iter_train.yaml"
CKPT_DIR="data/logs/checkpoints/etp_guardnav_v5_vlm"
SUBSET_EPS=300  # ~10x faster than full val_unseen (1839 eps)

mkdir -p outputs

run_triage () {
  local ITER="$1"
  local CKPT="${CKPT_DIR}/ckpt.iter${ITER}.pth"
  local EXP="eval_val_unseen_v5_iter${ITER}_triage"
  echo "===== START ${EXP} ====="
  python run.py \
    --exp_name "${EXP}" --run-type eval --exp-config "${CFG}" \
    GPU_NUMBERS 1 SIMULATOR_GPU_IDS [0] TORCH_GPU_IDS [0] TORCH_GPU_ID 0 NUM_ENVIRONMENTS 1 \
    EVAL.fast_eval False EVAL.CKPT_PATH_DIR "${CKPT}" \
    EVAL.EPISODE_COUNT "${SUBSET_EPS}" \
    EVAL.SPLIT "val_unseen" \
    IL.use_vlm_evidence True \
    TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING True \
    IL.back_algo control \
    > "outputs/${EXP}.log" 2>&1
  echo "===== DONE  ${EXP} ====="
}

# Three candidates, ordered by training-loss low points.
run_triage 24000
run_triage 26000
run_triage 27000

echo ""
echo "=== TRIAGE SUMMARY (success / spl / ndtw / sdtw) ==="
python - <<'PY'
import json
from pathlib import Path
base = Path("data/logs/eval_results")
iters = [24000, 26000, 27000]
print(f"{'iter':>8s}  {'success':>8s}  {'spl':>8s}  {'ndtw':>8s}  {'sdtw':>8s}")
for it in iters:
    exp = f"eval_val_unseen_v5_iter{it}_triage"
    files = sorted((base/exp).glob("stats_ckpt_*_*.json"))
    if not files:
        print(f"{it:>8d}  {'MISS':>8s}")
        continue
    d = json.loads(files[-1].read_text())
    print(f"{it:>8d}  {d.get('success',0):>8.4f}  {d.get('spl',0):>8.4f}  "
          f"{d.get('ndtw',0):>8.4f}  {d.get('sdtw',0):>8.4f}")
PY

echo ""
echo "ALL TRIAGE DONE — pick the winner and run scripts/eval_v5_full6split.sh ITER=<best>"
