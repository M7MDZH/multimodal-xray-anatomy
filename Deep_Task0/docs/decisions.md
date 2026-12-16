# Task 0 — Data Audit and Splits: Findings, Decisions and Limitations

Dataset: *A Multi-Class X-ray Image Dataset for Human Anatomy Classification* (Mendeley Data, v1, DOI 10.17632/dpzwsncw97.1)
Notebook: `notebooks/00_audit.ipynb` · Outputs: `results/audit/inventory.csv`, `splits/split_v1.csv`, `splits/fewshot/`

---
    
## 1. Findings

### 1.1 Inventory
- **1,256 images**, 7 classes; counts match the paper: Chest 353, Pelvis 246, Teeth 231, Leg 151, Hand 99, Neck 91, Head 85.
- All files are **`.jpg`** and all opened without errors (no corrupted files).
- **Colour mode:** 1,226 grayscale (`L`), **30 RGB — all 30 are Teeth.** → potential shortcut (colour mode reveals the class).
- **Image shape (median aspect ratio, width / height):**
  - **Teeth 1.98** — the only landscape class (dental panoramic)
  - **Pelvis 0.41** — unusually tall and narrow
  - Chest 0.82; Hand, Head, Leg, Neck ≈ 0.80
- **Hand, Leg and Neck share the identical median size (1576 × 1976)** → likely the same scanner or export setting.

### 1.2 Exact duplicates (SHA-256)
- **109 images** are byte-identical copies, forming **49 groups** (60 redundant copies, ≈5% of the dataset).
- Some groups contain 3 or more copies.
- **No label conflicts:** every copy carries the same label as its twins.

### 1.3 Near-duplicates (perceptual hash, pHash, 64-bit)
- All **788,140 image pairs** compared by Hamming distance.
- **1,204 pairs** at distance ≤ 10. Distribution: 0 → 102 · 2 → 9 · 4 → 31 · 6 → 94 · 8 → 273 · 10 → 695.
- All distances are even, because pHash thresholds at the median, so every hash has the same number of 1-bits.
- **19 pairs at distance 0 have different SHA-256** → hidden duplicates (re-saved or resized copies) that byte hashing missed. Visual spot checks confirmed they are the same X-ray. Examples: a Leg family of 7 (images 615–621), a Chest triplet (11, 198, 199). All share the same label.
- **Visual review by distance** (3 sample pairs per distance):
  - **2, 4, 6:** the same X-ray with **brightness / contrast / blur changes** → the dataset appears to contain **augmented copies**. This may partly explain the >95% accuracy reported for this dataset.
  - **8, 10:** different patients.
- **Cross-label pairs:** only 3 pairs at distance ≤ 10 had different labels — all **Head vs. Neck at distance 10** (images 461, 509, 528 vs. 715). The pair 461 / 715 was inspected: different patients, but **the same type of view** (frontal skull / sinus view showing skull and upper cervical spine), one labelled Head and one Neck → **Head/Neck label overlap** in the dataset.
- **Burned-in text strips and "R" side markers** are present on some images; some strips appear to contain patient details such as age → possible shortcut and a privacy note.

### 1.4 Grouping and chaining
- Grouping by union-find (connected components) over near-duplicate links.
- **Threshold sensitivity experiment:**

  | pHash threshold | Groups | Largest group |
  |---|---|---|
  | 0 | 1,187 | 7 |
  | 2 | 1,180 | 7 |
  | 4 | 1,157 | 14 |
  | 6 | 1,109 | **55** |

- At threshold 6, **chaining** merged **55 images of different patients** into one group (A≈B≈C… links), which would have broken the stratified split.
- At threshold 4, the largest group (14) mixes copies of one patient with a few look-alikes; acceptable over-grouping.

### 1.5 Split
- **StratifiedGroupKFold**, 20 folds, `shuffle=True`, `random_state=42`; folds of 62–63 images.
- Folds 0–13 → train, 14–16 → val, 17–19 → test.
- **Train 882 (70.2%) · Val 188 (15.0%) · Test 186 (14.8%).**
- Class proportions are within **±1 percentage point** across all three splits.
- **No group crosses splits** (max splits per group = 1).

### 1.6 Shortcut audit (metadata only — no pixels)
- Logistic regression (standardised features) on **width, height, aspect ratio**; trained on train, evaluated on **validation** (test untouched).
- **Macro-F1 0.49** (accuracy 0.65) vs. ≈0.14 for random guessing over 7 classes.
- Per-class F1: **Teeth 1.00**, Pelvis 0.83, Chest 0.62, Leg 0.50, Head 0.47, **Hand 0.00, Neck 0.00** (Hand and Neck have the same size as Leg).
- → Image **shape alone reveals much of the label**, especially Teeth and Pelvis. High CNN scores on these classes cannot by themselves prove the model learned anatomy.
- Accuracy (0.65) exceeds macro-F1 (0.49) because the large Chest class does well while small classes score 0 — this is why macro-F1 is the main metric.

---

## 2. Decisions

| # | Decision | Reason |
|---|---|---|
| 1 | Methodology frozen with ChatGPT's 11 amendments (see the coordination thread) | Shared plan for both students |
| 2 | **All images converted to grayscale (`L`) before being replicated to 3 channels**, for every model | 30 RGB images are all Teeth → colour mode is a shortcut |
| 3 | **Duplicates are kept and grouped, not deleted** | Grouping prevents leakage without changing class counts |
| 4 | **Near-duplicate threshold: pHash Hamming distance ≤ 4** | Visual review (≤6 = same X-ray) + chaining experiment (6 → 55-image group of different patients) |
| 5 | Exact duplicates handled automatically (identical bytes → pHash distance 0) | No separate step needed |
| 6 | `group_id` from union-find; one `group_id` per family | Families stay together in one split |
| 7 | **Split: StratifiedGroupKFold(20, shuffle=True, random_state=42), folds 14/3/3** | 70/15/15, stratified by label, group-aware |
| 8 | **`splits/split_v1.csv` is frozen**; schema: `image_id, filepath, label, label_idx, group_id, split` | Every task uses the same split |
| 9 | **`label_idx` = alphabetical order:** Chest 0, Hand 1, Head 2, Leg 3, Neck 4, Pelvis 5, Teeth 6 | Identical class indices for both students |
| 10 | **Few-shot subsets:** train only, one image per family, nested (k = 1 ⊂ 4 ⊂ 8 ⊂ 16), seeds 0/1/2 → 12 files in `splits/fewshot/` (7 / 28 / 56 / 112 images) | Identical subsets for the CNN and the linear probe |
| 11 | **Test set is used only for final evaluation**; all exploration (shortcut audit included) on validation | Project rule |
| 12 | Split file verified by automated checks (size, unique IDs, no group crossing, all classes in every split, few-shot files nested / train-only / one per family / exactly k per class) | Reproducibility |

`split_v1.csv` SHA-256 fingerprint (first 16 characters): `________________` ← fill in and compare with Mohammad's.

---

## 3. Limitations

1. **Visual threshold review was a spot check** (3 pairs per distance), not an exhaustive review.
2. **Threshold 4 leaves some real duplicates ungrouped** (edited copies at distance 6) → a small amount of residual leakage is possible.
3. **Over-grouping:** the largest group (14) contains a few different patients; harmless for leakage, slightly reduces sampling freedom.
4. **pHash is not robust to heavy cropping or rotation**; the optional CLIP-embedding duplicate check was not run.
5. **The shape shortcut cannot be removed by resizing:** stretching distorts panoramics, padding reveals the aspect ratio through the bars.
6. **Burned-in text and side markers were not masked**; models could use them.
7. **Head/Neck label ambiguity** in the original dataset (same view type labelled differently).
8. The dataset appears to contain **augmented copies** (brightness/blur), which likely inflates accuracy reported elsewhere.