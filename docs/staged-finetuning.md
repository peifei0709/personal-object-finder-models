# Staged MobileNetV3 fine-tuning

The fully unfrozen CPU pilot increased recall but produced too many false
matches. The next controlled experiment first trains the Siamese projection
head, then unfreezes only the final MobileNetV3 feature blocks. This preserves
most pretrained features while adapting the highest-level representation.

Recommended GPU run:

```powershell
python scripts/train_siamese.py `
  --epochs 10 `
  --head-epochs 3 `
  --unfreeze-last-blocks 3 `
  --learning-rate 0.00003 `
  --batch-size 32 `
  --name siamese_staged_blocks3
```

Use the same pair manifests as the pretrained baseline and earlier Siamese
pilots. Select the checkpoint and similarity threshold using validation F1;
report the test set only after selection. Compare accuracy, precision, recall,
and F1 against `results/mobilenetv3_pilot.json`.

The generated artifact JSON records `head_epochs` and
`unfreeze_last_blocks`. The checkpoint itself is ignored because it is too
large for Git; commit the metrics JSON and curve image after the run.
