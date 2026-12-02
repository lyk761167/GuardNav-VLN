#!/usr/bin/env bash
# B7 — full 6-split eval of the winner v5 VLM ckpt.
# Usage:
#   ITER=24000 bash scripts/eval_v5_full6split.sh
#
# IMPORTANT: pass IL.use_vlm_evidence True so eval uses the same VLM signals
# the model was fine-tuned with. Without it the 5 VLM slots default to v4
# topology proxies and the v5 adapter sees an OOD distribution.

set -euo pipefail

: "${ITER:?must set ITER, e.g. ITER=24000}"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 GLOG_minloglevel=2 MAGNUM_LOG=quiet

CKPT="data/logs/checkpoints/etp_guardnav_v5_vlm/ckpt.iter${ITER}.pth"
CFG="run_r2r/iter_train.yaml"
TAG="v5_vlm_iter${ITER}"

mkdir -p outputs

run_eval () {
  local EXP="$1"; shift
  echo "===== START ${EXP} ====="
  python run.py \
    --exp_name "${EXP}" --run-type eval --exp-config "${CFG}" \
    GPU_NUMBERS 1 SIMULATOR_GPU_IDS [0] TORCH_GPU_IDS [0] TORCH_GPU_ID 0 NUM_ENVIRONMENTS 1 \
    EVAL.fast_eval False EVAL.CKPT_PATH_DIR "${CKPT}" \
    IL.use_vlm_evidence True \
    TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING True IL.back_algo control \
    "$@" > "outputs/${EXP}.log" 2>&1
  echo "===== DONE  ${EXP} ====="
}

run_eval "eval_val_unseen_${TAG}" \
  EVAL.SPLIT "val_unseen"

run_eval "eval_pi_ambiguous_${TAG}" \
  EVAL.SPLIT "ambiguous" \
  TASK_CONFIG.DATASET.DATA_PATH data/datasets/pi_r2rce_bertidx/{split}/{split}_bertidx.json.gz \
  TASK_CONFIG.TASK.NDTW.GT_PATH data/datasets/pi_r2rce_bertidx/{split}/{split}_gt.json.gz \
  TASK_CONFIG.TASK.SDTW.GT_PATH data/datasets/pi_r2rce_bertidx/{split}/{split}_gt.json.gz

run_eval "eval_pi_partial_conflict_${TAG}" \
  EVAL.SPLIT "partial_conflict" \
  TASK_CONFIG.DATASET.DATA_PATH data/datasets/pi_r2rce_bertidx/{split}/{split}_bertidx.json.gz \
  TASK_CONFIG.TASK.NDTW.GT_PATH data/datasets/pi_r2rce_bertidx/{split}/{split}_gt.json.gz \
  TASK_CONFIG.TASK.SDTW.GT_PATH data/datasets/pi_r2rce_bertidx/{split}/{split}_gt.json.gz

run_eval "eval_pi_infeasible_${TAG}" \
  EVAL.SPLIT "infeasible" \
  TASK_CONFIG.DATASET.DATA_PATH data/datasets/pi_r2rce_bertidx/{split}/{split}_bertidx.json.gz \
  TASK_CONFIG.TASK.NDTW.GT_PATH data/datasets/pi_r2rce_bertidx/{split}/{split}_gt.json.gz \
  TASK_CONFIG.TASK.SDTW.GT_PATH data/datasets/pi_r2rce_bertidx/{split}/{split}_gt.json.gz

run_eval "eval_r2rie_direction_${TAG}" \
  EVAL.SPLIT "val_unseen_error_v1_direction" \
  TASK_CONFIG.DATASET.DATA_PATH data/datasets/R2RIE_CE/R2RIE_CE_1_3_v1/{split}/{split}_bertidx.json.gz \
  TASK_CONFIG.TASK.NDTW.GT_PATH data/datasets/R2RIE_CE/R2RIE_CE_1_3_v1/{split}/{split}_gt.json.gz \
  TASK_CONFIG.TASK.SDTW.GT_PATH data/datasets/R2RIE_CE/R2RIE_CE_1_3_v1/{split}/{split}_gt.json.gz

run_eval "eval_r2rie_object_${TAG}" \
  EVAL.SPLIT "val_unseen_error_commonsense_v1_object" \
  TASK_CONFIG.DATASET.DATA_PATH data/datasets/R2RIE_CE/R2RIE_CE_1_3_v1/{split}/{split}_bertidx.json.gz \
  TASK_CONFIG.TASK.NDTW.GT_PATH data/datasets/R2RIE_CE/R2RIE_CE_1_3_v1/{split}/{split}_gt.json.gz \
  TASK_CONFIG.TASK.SDTW.GT_PATH data/datasets/R2RIE_CE/R2RIE_CE_1_3_v1/{split}/{split}_gt.json.gz

echo ""
echo "=== 6-SPLIT SUMMARY ${TAG} (success / spl / ndtw / sdtw) ==="
TAG_PY="${TAG}" python - <<'PY'
import json, os
from pathlib import Path
TAG = os.environ["TAG_PY"]
base = Path("data/logs/eval_results")
splits = [
    ("val_unseen",          f"eval_val_unseen_{TAG}"),
    ("pi_ambiguous",        f"eval_pi_ambiguous_{TAG}"),
    ("pi_partial_conflict", f"eval_pi_partial_conflict_{TAG}"),
    ("pi_infeasible",       f"eval_pi_infeasible_{TAG}"),
    ("r2rie_direction",     f"eval_r2rie_direction_{TAG}"),
    ("r2rie_object",        f"eval_r2rie_object_{TAG}"),
]
print(f"{'split':>22s}  {'success':>8s}  {'spl':>8s}  {'ndtw':>8s}  {'sdtw':>8s}")
rows = []
for name, exp in splits:
    files = sorted((base/exp).glob("stats_ckpt_*_*.json"))
    if not files:
        print(f"{name:>22s}  MISS")
        continue
    d = json.loads(files[-1].read_text())
    print(f"{name:>22s}  {d.get('success',0):>8.4f}  {d.get('spl',0):>8.4f}  "
          f"{d.get('ndtw',0):>8.4f}  {d.get('sdtw',0):>8.4f}")
    rows.append({"split": name, **{k: d.get(k) for k in ("success","spl","ndtw","sdtw")}})
Path(f"outputs/eval_6splits_{TAG}.summary.json").write_text(json.dumps(rows, indent=2))
PY

echo ""
echo "ALL DONE ${TAG}"
