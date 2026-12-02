# GuardNav-VLN

[Yukang Lou](https://orcid.org/0009-0005-7391-6356)<sup>1</sup> &nbsp;
[Zilong Xiao](https://orcid.org/0009-0000-0896-366X)<sup>1</sup> &nbsp;
[Zhen Cao](https://a4152684.github.io/)<sup>1</sup> &nbsp;
[Hongjuan Zhang](https://jszy.whu.edu.cn/zhanghongjuan/zh_CN/index.htm)<sup>1,*</sup> &nbsp;
[Zhen Dong](https://dongzhenwhu.github.io/index.htm)<sup>1</sup> &nbsp;
[Bijun Li](https://jszy.whu.edu.cn/libijun/)<sup>1</sup>

<sup>1</sup> State Key Laboratory of Information Engineering in Surveying, Mapping and Remote Sensing, Wuhan University, Hubei

<sup>*</sup> Corresponding author.

## 1. Directory layout

```text
GuardNav_v5_vlm/
├── run.py                      
├── run_r2r/
│   ├── iter_train.yaml         
│   └── r2r_vlnce.yaml          
├── scripts/
│   ├── smoke_train_vlm_50iter.sh   
│   ├── finetune_v5_vlm.sh          
│   ├── eval_v5_triage.sh           
│   └── eval_v5_full6split.sh      
├── vlnce_baselines/            
│   └── common/vlm_evidence.py  
├── src/adapter/                
├── habitat_extensions/         
├── bert_config/                
└── environment.yaml
```

## 2. Prerequisites

| Item | Requirement | Note |
|---|---|---|
| Conda env | `guardce` (from `environment.yaml`) | Python 3.6, habitat-sim 0.1.7, PyTorch, OpenAI CLIP |
| habitat-lab | v0.1.7 checkout | `pip install -e` into the env |
| CLIP weights | `~/.cache/clip/ViT-B-32.pt` (338 MB) | auto-downloaded on first run if missing |
| GPU | CUDA GPU(s) | scripts default to `CUDA_VISIBLE_DEVICES=2,3` (train) / `2` (eval) |

Setup: create the env with `conda env create -f environment.yaml`,
`pip install -e` the habitat-lab v0.1.7 checkout, and install the official
OpenAI CLIP package (the `openai/CLIP` repository). Activate the env
before running any script (scripts invoke `python` directly).

## 3. Data and model weight preparation (one-time)

Data and model weights: [Hugging Face: SoundDiff-VLN](https://huggingface.co/lykhaixing/SoundDiff-VLN).

The `data/` directory is excluded from this repository. Download and extract the data locally, then set `SRC` below to the location of your prepared data directory.

```bash
cd GuardNav_v5_vlm
SRC=/path/to/data   # adjust to your local copy

mkdir -p data/datasets data/logs/checkpoints
ln -s $SRC/scene_datasets              data/scene_datasets
ln -s $SRC/datasets/R2R_VLNCE_v1-2_preprocessed_BERTidx  data/datasets/
ln -s $SRC/datasets/R2R_VLNCE_v1-2_preprocessed          data/datasets/
ln -s $SRC/datasets/pi_r2rce_bertidx                     data/datasets/
ln -s $SRC/datasets/R2RIE_CE                             data/datasets/
ln -s $SRC/pretrained                  data/pretrained
ln -s $SRC/ddppo-models                data/ddppo-models
ln -s $SRC/wp_pred                     data/wp_pred
ln -s $SRC/connectivity_graphs.pkl     data/connectivity_graphs.pkl

```

What each item is used for:

| Path | Used by |
|---|---|
| `data/scene_datasets/mp3d/` | Habitat simulation (~42 GB) |
| `data/datasets/R2R_VLNCE_v1-2_preprocessed_BERTidx/` | training + val_unseen episodes |
| `data/datasets/R2R_VLNCE_v1-2_preprocessed/` | GT paths for NDTW/SDTW metrics |
| `data/datasets/pi_r2rce_bertidx/` | PI-Ambiguous / PI-Conflict / PI-Infeasible eval |
| `data/datasets/R2RIE_CE/` | direction-error / object-error eval |
| `data/pretrained/ETP/.../model_step_82500.pt` | pretrained backbone |
| `data/ddppo-models/` | depth encoder |
| `data/wp_pred/check_cwp_bestdist_hfov90` | waypoint predictor (hardcoded in trainer) |
| `data/connectivity_graphs.pkl` | navigation graphs |

### Model weights

For model weight downloads and checkpoint releases, visit the same [Hugging Face page](https://huggingface.co/lykhaixing/SoundDiff-VLN).

Model weights are not included in this GitHub repository. Place the required checkpoints at the paths expected by the configurations and scripts:

| Checkpoint | Expected local path |
|---|---|
| GuardNav v5 evaluation checkpoint | `data/logs/checkpoints/etp_guardnav_v5_vlm/ckpt.iter<N>.pth` |
| GuardNav v4 warm-start checkpoint | `data/logs/checkpoints/etp_guardnav_v4_noleak/ckpt.iter22000.pth` |
| ETPNav pretrained backbone | `data/pretrained/ETP/mlm.sap_r2r/ckpts/model_step_82500.pt` |
| Depth encoder | `data/ddppo-models/gibson-2plus-resnet50.pth` |
| Waypoint predictor (R2R) | `data/wp_pred/check_cwp_bestdist_hfov90` |

Replace `<N>` with the checkpoint iteration used for evaluation. The full evaluation script selects it with `ITER=<N>`.

## 4. How to run

All commands must be executed **from this folder** (relative `data/` paths).
Override GPUs with `CUDA_VISIBLE_DEVICES=...` if needed.

### Step 0 — smoke test (optional, ~minutes)

Verifies CLIP text encoding + evidence wiring, finite loss:

```bash
bash scripts/smoke_train_vlm_50iter.sh
```

### Step 1 — training (fine-tune from v4)

Warm-starts, trains to iter 27000 with
2-GPU DDP, saves every 500 iters:

```bash
bash scripts/finetune_v5_vlm.sh
```

Skip this step if you only want to evaluate the existing checkpoints.

### Step 2 — checkpoint triage

Sweeps iters 24000 / 26000 / 27000 on a 300-episode val_unseen subset and
prints a summary table:

```bash
bash scripts/eval_v5_triage.sh
```

### Step 3 — full 6-split evaluation

Evaluates the chosen checkpoint on val_unseen + 3 PI splits + 2 R2RIE splits:

```bash
ITER=24000 bash scripts/eval_v5_full6split.sh
```

## 5. Outputs

| What | Where |
|---|---|
| console logs | `outputs/<exp_name>.log` |
| per-split metrics | `data/logs/eval_results/<exp_name>/stats_ckpt_*.json` |
| 6-split summary | `outputs/eval_6splits_v5_vlm_iter<N>.summary.json` |
| new checkpoints | `data/logs/checkpoints/etp_guardnav_v5_vlm/` |
| tensorboard | `data/logs/tensorboard_dirs/` |

Metrics reported: success (SR), spl, ndtw, sdtw (plus NE/OS in stats files).

## 6. Pitfalls

- **`IL.use_vlm_evidence True` must be passed at both train and eval time.**
- Always run from this folder; every data path in the configs is relative.
- Do not enable `VIDEO_OPTION` when producing reported metrics: it makes the
  eval graph use real simulator coordinates instead of estimated ones.
- Evidence extraction is oracle-free by design ; teacher/GT signals are used
  only inside training losses and metric computation.

## Citing

If you find GuardNav useful in your research or applications, please consider giving us a star 🌟 and citing our paper. Our paper has been accepted by **AAAI-27**.

## Acknowledgement

Our work is primarily based on the following codebases: [ETPNav](https://arxiv.org/abs/2304.03047), [BEVBert](https://arxiv.org/abs/2212.04385), and [I2EDL](https://arxiv.org/abs/2406.05080). We are sincerely grateful for their work.
