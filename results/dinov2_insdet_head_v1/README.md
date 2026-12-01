# DINOv2 matching-head training

This run trains a residual matching head on frozen DINOv2-small features. It does not update the DINOv2 backbone. SAM was not trained.

InsDet provides 12,000 training pairs, 1,000 validation pairs and 4,000 test pairs. Drive photos were excluded from training. The image paths do not overlap across splits. Object identities are shared across the profile-view splits, and near-duplicate content has not been audited. The test set includes scene crops, which differ from the profile images used for validation.

| Model | Validation F1 | Test F1 | Test precision | Test recall |
|---|---:|---:|---:|---:|
| Pretrained DINOv2 | 0.9615 | 0.3343 | 0.9926 | 0.2010 |
| Trained matching head | 0.9911 | 0.6096 | 0.9844 | 0.4415 |

Each model uses its own threshold selected on validation. The trained head was selected at epoch 15. Low test recall remains a problem. These are image-pair metrics, not full-scene localization or mobile task success rates. The app trial currently uses pretrained DINOv2.

## Evidence

- `config.json`: optimizer, learning rate, seed, environment and limitations.
- `history.csv` and `progress.json`: recorded values for all 15 epochs.
- `metrics.json`: baseline, validation and test metrics.
- `curves.png`: training loss and validation F1.
- `test_predictions.csv`: all 4,000 test predictions.
- `success-examples.jpg` and `failure-examples.jpg`: ten input pairs and predictions each.
- `tensorboard/`: events exported from the saved epoch history after training. These are not live training logs and do not establish epoch duration.
- `best.pt`: local trained head checkpoint.
- `features.pt`: local cached backbone features.

Run training from the repository root:

```powershell
python scripts/train_dinov2_matcher.py
python scripts/export_dinov2_training_evidence.py
python -m tensorboard.main --logdir results/dinov2_insdet_head_v1/tensorboard
```

Remaining evidence: a TensorBoard interface screenshot, manually scored full-scene tests, and real Android camera trials. The fixed ten-scene comparison records trained-head candidates and both Gemini variants. The yellow app uses pretrained DINOv2 and Base Gemini. Identify the variant in every result.
