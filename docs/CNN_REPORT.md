# Dataset Audit and CNN Experiments

## Task 0 — Dataset Audit

The dataset contains 1,256 X-ray images across seven anatomical
classes. All images are stored in JPEG format. Of these, 1,226
are grayscale and 30 are RGB.

SHA-256 hashing identified 109 images belonging to 49 exact
duplicate groups, with no conflicting class labels.

Perceptual hashing using a Hamming distance threshold of 4
identified 59 additional candidate pairs, with no cross-class
candidate pairs.

The shared group-aware dataset split contains 882 training,
188 validation and 186 test images.

A logistic regression shortcut audit using image width, height
and aspect ratio achieved 65.43% validation accuracy and 48.85%
macro-F1. The Teeth class achieved an F1-score of 1.00 using
image dimensions alone, indicating a substantial risk of
shortcut learning.

## Task 1 — Supervised CNN

An ImageNet-pretrained ResNet-50 was fine-tuned for anatomical
classification. Its original classification layer was replaced
with a seven-class linear layer.

All images were converted to grayscale and subsequently to three
channels, resized to 224 x 224 pixels, and normalized using
ImageNet statistics.

Training configuration:

- Optimizer: AdamW
- Learning rate: 0.0001
- Weight decay: 0.0001
- Batch size: 16
- Epochs: 15
- Random seed: 42
- Hardware: NVIDIA RTX 4050 Laptop GPU
- Loss: weighted cross-entropy
- Model selection: validation macro-F1

Inverse-frequency class weights were calculated exclusively from
the training set to reduce the influence of class imbalance.

### Results

| Split | Accuracy | Macro-F1 |
|---|---:|---:|
| Validation | 98.94% | 98.59% |
| Test | 97.85% | 95.92% |

The best checkpoint was selected at epoch 2.
Total training time was approximately 8.35 minutes.

## Task 3 — Few-Shot CNN

The CNN was fine-tuned using 1, 4, 8 and 16 labeled images per
class, with three random seeds (0, 1 and 2) for each setting.

The exact predefined subsets shared with the BiomedCLIP experiments
were used. Each experiment started from fresh ImageNet-pretrained
weights to prevent leakage from the fully supervised CNN.

All experiments used a fixed 15-epoch training schedule, AdamW
and a learning rate of 0.0001. Standard cross-entropy was used
because the few-shot subsets were class-balanced.

### Test Results (Mean +/- Standard Deviation)

| k | Total Images | Accuracy | Macro-F1 |
|---:|---:|---:|---:|
| 1 | 7 | 64.16% +/- 7.53% | 53.98% +/- 4.95% |
| 4 | 28 | 86.92% +/- 1.12% | 82.40% +/- 4.16% |
| 8 | 56 | 96.24% +/- 0.54% | 94.24% +/- 0.15% |
| 16 | 112 | 96.95% +/- 0.31% | 94.95% +/- 0.60% |

## Discussion

Based on the preliminary comparison with BiomedCLIP, the CNN
requires more labeled images to achieve comparable performance.

BiomedCLIP performs substantially better at k=1 and k=4.
The CNN reaches comparable performance at approximately k=8.

At k=16, ResNet-50 approaches the performance obtained using
the entire training dataset.

The final comparison should use the exact BiomedCLIP results
and include both models on a shared plot with error bars.

## Limitations

The dataset exhibits substantial metadata-related shortcuts.
Direct image resizing may introduce geometric distortion.

Perceptual hashing identifies candidate duplicates but does
not establish patient identity. Final duplicate verification
and burned-in marker observations should be consolidated with
the shared Task 0 audit.

The models were evaluated on a single dataset, limiting claims
about external generalization. ResNet-50 and BiomedCLIP also
differ in their pretraining and adaptation strategies.

## AI Assistance Declaration

ChatGPT was extensively used to assist with Python and PyTorch
implementation, debugging, experimental configuration, code
explanations and report preparation.

The experiments were executed locally by Mohammad using the
shared dataset splits. Reported CNN results were obtained from
the executed experiments.
