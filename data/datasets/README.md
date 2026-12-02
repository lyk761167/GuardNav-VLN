# Data Directory

**Due to the file size limit of the supplementary material, only a small
sample of each dataset is included here.** Every evaluation/training split
used by this project ships with a random subset of **100 episodes** (fixed
random seed 0); the corresponding ground-truth trajectory files were filtered
to the same 100 episode ids so metrics such as NDTW/SDTW remain computable.

## Included samples

| Dataset / split | Episodes (sample / full) | Files |
|---|---|---|
| R2R VLN-CE `train` | 100 / 10,819 | `R2R_VLNCE_v1-2_preprocessed_BERTidx/train/`, GT in `R2R_VLNCE_v1-2_preprocessed/train/` |
| R2R VLN-CE `val_unseen` | 100 / 1,839 | `R2R_VLNCE_v1-2_preprocessed_BERTidx/val_unseen/`, GT in `R2R_VLNCE_v1-2_preprocessed/val_unseen/` |
| PI-R2R-CE `ambiguous` | 100 / 300 | `pi_r2rce_bertidx/ambiguous/` |
| PI-R2R-CE `conflict` | 100 / 300 | `pi_r2rce_bertidx/conflict/` |
| PI-R2R-CE `infeasible` | 100 / 300 | `pi_r2rce_bertidx/infeasible/` |
| R2RIE-CE `direction` | 100 / 3,218 | `R2RIE_CE/R2RIE_CE_1_3_v1/val_unseen_error_v1_direction/` |
| R2RIE-CE `object` | 100 / 3,162 | `R2RIE_CE/R2RIE_CE_1_3_v1/val_unseen_error_commonsense_v1_object/` |

Each split directory contains `{split}_bertidx.json.gz` (episodes with
BERT-tokenized instructions) and `{split}_gt.json.gz` (ground-truth actions
and locations, keyed by episode id). File layout and formats are identical
to the full datasets, so the code runs on these samples without any
configuration change.

Note: numbers obtained on these 100-episode subsets will not match the
results reported in the paper, which use the full splits.

## Not included (too large)

Full versions of R2R VLN-CE and R2RIE-CE are public datasets; the full
PI-R2R-CE splits will be released with the paper.
