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

