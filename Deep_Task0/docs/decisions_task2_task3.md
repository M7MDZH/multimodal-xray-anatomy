# Task 2 — Zero-shot Vision-Language Classification

Notebook: `notebooks/02_zeroshot.ipynb` · Outputs: `embeddings/clip_vitb32.npy`, `embeddings/biomedclip.npy`, `results/zeroshot/zeroshot_results.csv`

## 2.1 Setup
- **General CLIP:** ViT-B-32, OpenAI weights (`open_clip`).
- **Medical model:** BiomedCLIP, `hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` (`open_clip` + `transformers`).
- Images converted to grayscale (`L`), then to 3 channels (Task 0 decision #2), then each model's own `preprocess`.
- Image and text embeddings are L2-normalised; prediction = class whose text embedding has the highest cosine similarity (argmax).
- **Image embeddings computed once** for all 1,256 images and both models, saved as `.npy` (1256 × 512). Row *i* of each file = row *i* of `split_v1.csv` (= `image_id` *i*).

## 2.2 Results (macro-F1)

| Model | Prompt strategy | Val | Test |
|---|---|---|---|
| CLIP | an X-ray of a {} | 0.71 | 0.75 |
| CLIP | a radiograph of the human {} | 0.78 | 0.79 |
| CLIP | a medical image showing the {} | 0.73 | 0.77 |
| CLIP | ensemble (3 templates) | 0.73 | 0.78 |
| BiomedCLIP | an X-ray of a {} | 0.73 | 0.71 |
| **BiomedCLIP** | **a radiograph of the human {}** ← selected on val | **0.83** | **0.79** |
| BiomedCLIP | a medical image showing the {} | 0.80 | 0.74 |
| BiomedCLIP | ensemble (3 templates) | 0.80 | 0.76 |

## 2.3 Findings
- **Language alone works fairly well:** zero labels → macro-F1 0.79 on test (vs. ≈0.14 random, 0.49 for the metadata-only shortcut model).
- **Prompt wording matters:** the same model ranges from 0.71 to 0.83 depending on the template. *"a radiograph of the human {}"* was the best or near-best template for **both** models on **both** splits — a robust finding.
- **Prompt ensembling** (average of the 3 normalised text embeddings per class, re-normalised) did **not** beat the best single template: it lands between the best and weaker templates, because one template is clearly stronger than the other two.
- **BiomedCLIP vs. CLIP:** BiomedCLIP won on validation with every strategy, but on test the selected template tied (0.79 vs. 0.79) and CLIP scored higher on 3 of 4 strategies. With ~188 images per split, differences below ≈0.05 are within noise.
- **Failure analysis — general CLIP (val, template 1):**
  - A **"Neck magnet"**: 54 predictions of Neck, only 14 correct (precision 0.26, recall 0.93).
  - **Pelvis → Neck: 29 of 37** (Pelvis recall 0.22). Hypothesis: the lower spine visible in pelvis X-rays resembles the cervical spine.
  - Chest → Neck: 10; Leg → Hand: 9.
- **Failure analysis — BiomedCLIP + "radiograph" (test, the selected setup):**
  - Per class (P / R / F1): Chest 1.00 / 0.88 / 0.94 · Hand 0.75 / 1.00 / 0.86 · Head 0.46 / 0.92 / 0.61 · Leg 0.94 / 0.74 / 0.83 · Neck 0.45 / 0.36 / 0.40 · Pelvis 0.97 / 0.86 / 0.91 · Teeth 0.97 / 1.00 / 0.99. Accuracy 0.85, macro-F1 0.79.
  - The Pelvis problem is **fixed** (recall 0.86), but the magnet moves to **Head**: **Neck → Head: 9 of 14** (Neck recall 0.36, Head precision 0.46).
  - Other confusions: Leg → Hand 5, Chest → Neck 4, Pelvis → Head 4.
  - Errors occur between **anatomical neighbours / visually similar parts**. The Head ↔ Neck confusion matches the **Head/Neck label overlap** found in Task 0 (e.g. "Neck" images showing the whole skull, image 715).
  - Teeth is near-perfect for both models (dental panoramics are visually unique).

## 2.4 Decisions
| # | Decision | Reason |
|---|---|---|
| T2-1 | Models: CLIP ViT-B-32 (OpenAI) and BiomedCLIP | Spec: one general, one medical model |
| T2-2 | Templates: "an X-ray of a {}", "a radiograph of the human {}", "a medical image showing the {}" + ensemble | Spec: ≥3 templates + ensembling |
| T2-3 | Model and prompt strategy **selected on validation only**: **BiomedCLIP + "a radiograph of the human {}"** | Best val macro-F1 (0.83) |
| T2-4 | **BiomedCLIP is the model used in Task 3** | Spec: "the better model from Task 2" (chosen on val; not changed after seeing test) |
| T2-5 | Test set evaluated **once**, after selection; all strategies reported | Avoid test-set tuning |
| T2-6 | Results stored in the shared schema (`task, method, model, k, seed, split, accuracy, macro_f1`), k = 0 | Easy merging with Task 1 / Task 3 |

## 2.5 Limitations
1. **Small splits** (188 val / 186 test): differences < ≈0.05 are not reliable; no confidence intervals computed yet (bootstrap planned).
2. Only 3 templates tried; class names are single lowercase words.
3. The template "an X-ray of a {}" produces "an X-ray of a teeth" (grammar), which may hurt that template slightly.
4. CLIP-style preprocessing resizes and **center-crops to 224×224**, so very wide (Teeth) or tall (Pelvis) images lose parts of the image.
5. BiomedCLIP was chosen on val but tied with CLIP on test — the "medical model is better" conclusion is not robust in this dataset.

---

# Task 3 — Few-shot Adaptation (linear-probe side)

Notebook: `notebooks/03_fewshot.ipynb` · Outputs: `results/fewshot/probe_results.csv`, `results/figures/fewshot_probe.png`

## 3.1 Method
- **Linear probe** = multinomial logistic regression (one linear layer + softmax, cross-entropy) on **frozen** BiomedCLIP image embeddings.
- Recipe **fixed before evaluation, no tuning:** scikit-learn `LogisticRegression(max_iter=1000)` with defaults (L2, C = 1.0, lbfgs); no feature scaling (embeddings already L2-normalised).
- Training data: the Task 0 few-shot files `splits/fewshot/k{k}_seed{seed}.csv` (train only, one image per group, nested, exactly k per class), k = 1, 4, 8, 16, seeds 0, 1, 2 → 12 runs.
- Each run evaluated on val and test (test only measured, never used for choices).

## 3.2 Results (test macro-F1)

| k | seed 0 | seed 1 | seed 2 | mean ± std |
|---|---|---|---|---|
| 1 | 0.93 | 0.83 | 0.77 | **0.843 ± 0.078** |
| 4 | 0.93 | 0.94 | 0.91 | **0.926 ± 0.013** |
| 8 | 0.93 | 0.95 | 0.94 | **0.940 ± 0.011** |
| 16 | 0.94 | 0.94 | 0.95 | **0.943 ± 0.006** |

Zero-shot reference (BiomedCLIP, selected template, test): 0.79.

## 3.3 Findings
- **One labelled image per class already rivals the text prompts**, and from **k = 4** the probe clearly beats zero-shot (its whole error bar lies above 0.79).
- At **k = 1 the result depends heavily on which image is drawn** (0.77–0.93; std 0.078); the error bar overlaps the zero-shot line.
- Performance **plateaus** around k = 4–8 (0.93 → 0.94); variance shrinks steadily with k (std 0.078 → 0.006).
- BiomedCLIP embeddings separate the 7 classes well, consistent with the spec's remark that plain classification on this dataset is easy.

## 3.4 Limitations
1. Std is computed over only 3 seeds.
2. Probe hyper-parameters (C) not tuned; a different C might change low-k results.
3. Possible **residual leakage**: edited near-duplicates at pHash distance 6 were not grouped (Task 0 threshold = 4), so a few test images may be copies of training flashcards.
4. Prompt learning (CoOp, bonus) not done.
5. **Pending:** the CNN curve (Mohammad) on the same files, to answer "at what k does the CNN catch up?"