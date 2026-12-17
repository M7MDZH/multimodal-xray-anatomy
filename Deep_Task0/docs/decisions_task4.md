# Task 4 — Text-to-Image Retrieval

Notebook: `notebooks/04_retrieval.ipynb` · Outputs: `results/retrieval/queries.csv`, `results/retrieval/retrieval_results.csv`, `results/figures/retrieval_neck_success.png`, `results/figures/retrieval_teeth_success.png`, `results/figures/retrieval_chest_failure.png`

## 4.1 Method
- **Model:** BiomedCLIP (the model selected on validation in Task 2).
- **Search pool:** the 186 **test** images (spec: "a text query returns the top-k test images").
- **Ranking:** the query is encoded by BiomedCLIP's text encoder; images are ranked by **cosine similarity** between L2-normalised text and image embeddings (image embeddings reused from `embeddings/biomedclip.npy`).
- **Relevance:** an image is relevant if its class label equals the query's target class.
- **Metrics:** Precision@5, Precision@10, and Average Precision over the full ranking (`sklearn.metrics.average_precision_score`); **mAP** = mean AP over all queries.

## 4.2 Queries (fixed and saved before any search)
- **7 class-name queries**, using the best Task 2 template: "a radiograph of the human {class}".
- **6 free-text queries:**

| Query | Target |
|---|---|
| PA and lateral thoracic radiograph | Chest |
| periapical bitewing film | Teeth |
| shin bone (tibia) radiograph | Leg |
| x-ray of wrist and fingers | Hand |
| sacroiliac joint and hip radiograph | Pelvis |
| craniovertebral junction (C1-C2) lateral view | Neck |

- Queries describe only what the dataset annotates (body part). A draft query "broken shin x-ray" was rewritten without "broken" (no fracture labels); "mandible and TMJ lateral oblique" was dropped because its target was ambiguous (Head vs. Teeth — dental panoramics also show the mandible and TMJ).

## 4.3 Results

| Query | Target | P@5 | P@10 | AP |
|---|---|---|---|---|
| a radiograph of the human chest | Chest | 1.0 | 1.0 | 1.00 |
| a radiograph of the human hand | Hand | 1.0 | 1.0 | 0.99 |
| a radiograph of the human head | Head | 0.4 | 0.5 | 0.56 |
| a radiograph of the human leg | Leg | 0.8 | 0.9 | 0.78 |
| a radiograph of the human neck | Neck | 0.8 | 0.7 | 0.63 |
| a radiograph of the human pelvis | Pelvis | 0.8 | 0.8 | 0.72 |
| a radiograph of the human teeth | Teeth | 0.8 | 0.9 | 0.68 |
| PA and lateral thoracic radiograph | Chest | **0.2** | 0.4 | **0.55** |
| periapical bitewing film | Teeth | 1.0 | 0.9 | 0.86 |
| shin bone (tibia) radiograph | Leg | 0.6 | _fill_ | _fill_ |
| x-ray of wrist and fingers | Hand | 1.0 | _fill_ | _fill_ |
| sacroiliac joint and hip radiograph | Pelvis | 1.0 | _fill_ | _fill_ |
| craniovertebral junction (C1-C2) lateral view | Neck | 1.0 | _fill_ | _fill_ |

(_fill_ = copy from `results/retrieval/retrieval_results.csv`; run `print(ret.round(2).to_string())`.)

| Query type | P@5 | P@10 | mean AP |
|---|---|---|---|
| class name (7) | 0.80 | 0.829 | 0.765 |
| free text (6) | 0.80 | 0.750 | 0.766 |
| **all (13)** | | | **mAP ≈ 0.766** |

## 4.4 Findings
- **Class-name and free-text queries perform about the same on average** (mean AP 0.765 vs. 0.766), but free-text results vary more: some free-text queries are perfect, one fails badly.
- **Successes:**
  - "craniovertebral junction (C1-C2) lateral view" → 5/5 Neck, all **lateral** neck views, so both the anatomy and the view wording were matched.
  - "periapical bitewing film" → 5/5 Teeth (AP 0.86), even though the dataset contains **panoramic** dental X-rays, not periapical or bitewing films.
  - Demo query from the spec, "dental panoramic radiograph" (not part of the evaluation) → 5/5 Teeth.
- **Weak class query:** "a radiograph of the human head" (P@5 0.4, AP 0.56), consistent with the Head/Neck overlap found in Tasks 0 and 2.
- **Failure case — "PA and lateral thoracic radiograph" (P@5 0.2):** the top 5 contained 1 Chest and **4 Hand** images. Each of those hand images contains **two views in one image** (front + side, or two stacked views), the typical "PA and lateral/oblique" layout of hand and wrist radiographs; the dataset's chest images are single frontal views. **Hypothesis:** the view-layout words ("PA and lateral") dominated the anatomy word ("thoracic").
  - **Check (exploratory, not part of the evaluation, official query unchanged):** "thoracic radiograph" → **5/5 Chest**, which supports the hypothesis.
- **Burned-in text:** some retrieved neck images carry the text "Cervical Spine Lat View", so the model might partly match by reading text. However, the chest images carry "Chest P/A View" and the "PA" query still did not retrieve them, so there is no clear evidence that text reading drives retrieval. This was not tested formally.

## 4.5 Decisions
| # | Decision | Reason |
|---|---|---|
| T4-1 | Retrieval model: BiomedCLIP | Selected on validation in Task 2 |
| T4-2 | Search pool = 186 test images | Spec |
| T4-3 | Queries and targets written and saved **before** any search | Avoid choosing targets after seeing results |
| T4-4 | Only body-part queries (no laterality, fractures or other unannotated attributes) | Relevance must be checkable with the labels we have |
| T4-5 | Relevance = same class label; metrics P@5, P@10, AP, mAP | Spec |
| T4-6 | Figures: 2 successes (C1-C2 → Neck, periapical bitewing → Teeth) + 1 failure (PA and lateral thoracic → Hand) | Spec: top 5 for 3 queries incl. one failure |

## 4.6 Limitations
1. Only 13 queries; mAP is sensitive to individual queries.
2. Only BiomedCLIP evaluated for retrieval (general CLIP not compared).
3. Relevance is class-level only: view and projection (PA, lateral) are not annotated, so the "view" part of a query cannot be scored.
4. The influence of burned-in text was not tested (e.g. by masking text strips).
5. The confirming query "thoracic radiograph" was run on the test pool for explanation only; it is not part of the reported metrics.