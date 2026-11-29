# Gemini Fine-Tuning Evaluation on InsDet

## Task and data

The model receives an indoor scene with a red box around the target object. It returns one short sentence containing the object's name and its broad position in the image.

The dataset was prepared from InsDet. The tuning job used 240 training examples and 120 validation examples. The final comparison used 120 held-out images from different rooms. None of these test images were used for tuning.

## Model and evaluation

- Base model: Gemini 3.5 Flash
- Fine-tuning method: supervised multimodal tuning in Google Cloud
- Epochs: 4
- Adapter size: 4
- Temperature: 0
- Successful requests: 120/120 for each model

The main metric is complete accuracy. An answer is complete only when it includes both the correct object name and the correct broad image region. Equivalent wording, such as `top right` and `upper right`, is accepted.

## Results

| Model | Format validity | Object-name accuracy | Region accuracy | Complete accuracy |
|---|---:|---:|---:|---:|
| Base Gemini 3.5 Flash | 100.0% | 79.2% | 55.8% | 45.8% |
| Fine-tuned Gemini 3.5 Flash | 100.0% | 100.0% | 87.5% | 87.5% |

Fine-tuning improved complete accuracy by 41.7 percentage points. It also made the output more consistent: the tuned model named every requested object correctly. Its remaining errors were location errors, usually when an object near the left or right side was described as being in the center.

## Limitation

The images contain a red target box, so these results measure location guidance after the target has already been selected. They do not measure object detection without a box. A separate real-phone-photo test is still needed to show performance on the Android app's normal input.
