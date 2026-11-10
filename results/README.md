# Experiment results

## Pretrained MobileNetV3 pilot baseline

Run date: 2026-11-02

The pilot uses six physical instances from two visually similar household categories: three water bottles and three shampoo bottles. Washington capture sequence 1 is train, sequence 2 is validation, and sequence 4 is test. Adjacent frames from one capture sequence are never mixed across splits.

The evaluation contains 1,500 same-instance pairs and 1,500 same-category hard-negative pairs in each of validation and test. The decision threshold is selected only on validation and then kept unchanged for test.

| Split | Accuracy | Precision | Recall | F1 | Pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 0.8043 | 0.8994 | 0.6853 | 0.7779 | 3,000 |
| Test | 0.7653 | 0.8651 | 0.6287 | 0.7282 | 3,000 |

Threshold: `0.9589873171` cosine similarity.

### Interpretation

The pretrained features are conservative: precision is relatively high, but recall is substantially lower. This means many genuine same-object pairs are rejected when the view changes. That behavior supports the need for Siamese fine-tuning on difficult positive pairs. These controlled turntable results are only a baseline and must not be presented as final application performance; imperfect phone registration images, occlusion, clutter, and unseen object identities remain to be evaluated.

## Siamese CPU smoke test

The training pipeline was verified locally with a deliberately small balanced subset: 1,000 train, 1,000 validation, and 1,000 test pairs for two epochs. The MobileNetV3 backbone was frozen and only the learned projection/similarity head was trained.

| Split | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Validation | 0.8300 | 0.8423 | 0.8120 | 0.8269 |
| Test | 0.7610 | 0.7794 | 0.7280 | 0.7528 |

This result validates the code path but is not the proposal's final fine-tuned Model A result. It uses fewer pairs than the baseline evaluation and keeps the backbone frozen, so it must not be used as the final head-to-head comparison. The final experiment must run on GPU with the backbone unfrozen and identical full evaluation pairs for both models.

## Unfrozen-backbone CPU pilot

A second pilot unfroze the complete MobileNetV3 backbone and trained on 1,000 balanced pairs for two epochs with a `1e-5` learning rate. Validation and test both used the same complete 3,000-pair manifests as the pretrained baseline.

| Model | Test accuracy | Test precision | Test recall | Test F1 |
| --- | ---: | ---: | ---: | ---: |
| Pretrained MobileNetV3 baseline | 0.7653 | 0.8651 | 0.6287 | 0.7282 |
| Unfrozen Siamese CPU pilot | 0.6007 | 0.5662 | 0.8607 | 0.6831 |

The pilot increased recall substantially but produced too many false matches, reducing precision, accuracy, and F1. Validation F1 also fell from 0.7246 after epoch 1 to 0.6809 after epoch 2, so the epoch-1 checkpoint was retained. This is a useful failure result: fully unfreezing the backbone with only 1,000 pairs is unstable and does not beat the pretrained baseline overall.

The next experiment should use staged fine-tuning: train the projection head first, unfreeze only the final MobileNetV3 blocks, use all 6,000 training pairs, and apply early stopping on validation F1. The final run should use a GPU and repeat the unchanged 3,000-pair test evaluation.

## Staged fine-tuning experiment

Run date: 2026-11-10

This CPU experiment used all 6,000 balanced training pairs. The projection head
was trained for three epochs with the backbone frozen, then the final three
MobileNetV3 feature blocks were unfrozen for five epochs. Validation and test
used the same fixed 3,000-pair manifests as the pretrained baseline. The best
checkpoint and threshold were selected only from validation F1.

| Model | Test accuracy | Test precision | Test recall | Test F1 |
| --- | ---: | ---: | ---: | ---: |
| Pretrained MobileNetV3 baseline | 0.7653 | 0.8651 | 0.6287 | 0.7282 |
| Fully unfrozen Siamese pilot | 0.6007 | 0.5662 | 0.8607 | 0.6831 |
| Staged Siamese, final 3 blocks | 0.7637 | 0.6799 | 0.9967 | 0.8083 |

The staged model improves test F1 by 0.0801 over the pretrained baseline and
recovers nearly all positive pairs. However, accuracy is essentially unchanged
and precision falls by 0.1853. On the balanced test set it produces 1,495 true
positives, 5 false negatives, 796 true negatives, and 704 false positives. It
therefore remains unsafe to announce a match from one frame: repeated temporal
evidence and a stricter operating threshold are required.

Validation F1 reaches 0.9993 while test F1 is 0.8083. The split is separated by
capture session, so this gap indicates a substantial session/domain shift even
within the controlled Washington RGB-D data. These results do not establish
performance for unseen object identities, imperfect phone registration photos,
occlusion, or real clutter. Issue #3 must remain open until those evaluations
are added.

