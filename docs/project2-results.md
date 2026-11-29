# Project 2 Model Results

## Model A training

Model A uses Siamese MobileNetV3-Large. It compares the registered photo with the candidate boxes from Grounding DINO. I selected the threshold with the validation set and did not change it for the test set.

![Training and validation curves](../results/siamese_staged_blocks3_cpu_curves.png)

The graph shows the training and validation loss and accuracy from the staged fine-tuning run. I used the same code for the larger GPU run that produced the selected checkpoint. On 8,000 test pairs, that checkpoint reached 0.823 accuracy, 0.849 precision, 0.786 recall, and 0.816 F1. Its threshold was 0.805.

## Ten held-out phone images

None of these ten images was used as a registration photo. The red box is the Grounding DINO candidate chosen by MobileNetV3. I counted a result as correct only when the box was close enough to guide the user to the real object. A high similarity score did not count if the box was wrong.

| Test | Expected target | Model result | Strict result |
| --- | --- | --- | --- |
| 1. IMG_9879 | Dove bottle | 0.921; selected the mirror reflection instead of the physical bottle | Fail |
| 2. IMG_9880 | Nivea bottle | 0.830; selected the nearby pink bottle | Fail |
| 3. IMG_9881 | Nivea bottle | 0.891; correct bottle and usable box | Pass |
| 4. IMG_9882 | Nivea bottle | 0.930; correct bottle and usable box | Pass |
| 5. IMG_9883 | Nivea bottle | 0.891; correct bottle and usable box | Pass |
| 6. IMG_9884 | Nivea bottle | 0.923; box is loose and includes the larger pink device | Fail |
| 7. IMG_9885 | Nivea bottle | 0.791; below the 0.805 threshold, so no match was returned | Fail |
| 8. IMG_9886 | Nivea bottle | 0.814; selected the box in front of the target | Fail |
| 9. IMG_9887 | Dove bottle | 0.910; selected a thin background region | Fail |
| 10. IMG_9888 | Dove bottle | 0.923; selected yellow cleaning bottles | Fail |

The local models correctly located 3 of the 10 objects, giving an accuracy of **30%**. Most failures came from similar bottles, reflections, and loose candidate boxes. The Android app uses Gemini once after repeated local failures. That fallback is separate and does not change this 3/10 score.

### Marked inputs and outputs

| 1 | 2 |
| --- | --- |
| ![Test 1](assets/phone-final-10/IMG_9879_dove.jpg) | ![Test 2](assets/phone-final-10/IMG_9880_nivea.jpg) |
| ![Test 3](assets/phone-final-10/IMG_9881_nivea.jpg) | ![Test 4](assets/phone-final-10/IMG_9882_nivea.jpg) |
| ![Test 5](assets/phone-final-10/IMG_9883_nivea.jpg) | ![Test 6](assets/phone-final-10/IMG_9884_nivea.jpg) |
| ![Test 7](assets/phone-final-10/IMG_9885_nivea.jpg) | ![Test 8](assets/phone-final-10/IMG_9886_nivea.jpg) |
| ![Test 9](assets/phone-final-10/IMG_9887_dove.jpg) | ![Test 10](assets/phone-final-10/IMG_9888_dove.jpg) |

The full numeric output is in [`raw-results.json`](assets/phone-final-10/raw-results.json). The test can be repeated with `scripts/evaluate_phone_scenes.py` and `checkpoints/multisource_staged_gpu_v1.pt`. I left the model weights and original private photos out of Git.

## Gemini comparison

I tested base Gemini and fine-tuned Gemini on the same spatial-guidance test records. The prompts, scores, and problems are listed in [`gemini-finetuning-report.md`](gemini-finetuning-report.md). The `results` folder has the JSON and CSV output. In the app, Gemini writes the final location sentence and can run once as a fallback. Grounding DINO and MobileNetV3 are still tested separately.
