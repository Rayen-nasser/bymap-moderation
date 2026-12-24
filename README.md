# ByMap multilingual moderation

A small FastAPI service that moderates French, Arabic/Derja, and Arabizi text
with a rule → TF-IDF classifier → human-review cascade. An OCR endpoint
extracts image text and sends it through the same moderation function.

## What is included

- `data/dataset.csv`: 267 synthetic, anonymized examples using the required
  `id,text,format,label` schema. The original 240-row balanced benchmark (60
  examples per label, 80 per writing format, 20 in each label/format cell) is
  extended with 27 training-only examples (IDs 241–267) that broaden coverage
  of legitimate single-offer commercial posts and repetitive promotional
  posts. Totals are 86 acceptable, 60 hateful/insulting, 60 scam/fraud, 61
  spam; formats are 91 Arabic, 88 French, 88 Arabizi. The additions are used
  in training only, so the held-out benchmark is unchanged. No external corpus
  or user data is used. See [the annotation guide](data/annotation_guide.md).
- `data/unseen_test.json`: 48 self-made probe examples (4 per
  label × format cell) never used for training, validation, threshold
  selection, or the held-out test split, scored by
  `python -m evaluation.evaluate_unseen`.
- `app/rules.py`, `app/moderation.py`, `app/script.py`: high-precision scam
  rules, the word/character TF-IDF + Logistic Regression pipeline,
  a transparent French/Arabic/Arabizi script detector, and a global
  confidence threshold for human review (0.35 for every class), selected on
  validation data only.
- `POST /moderate/text`: classify submitted text. A rule match or a model
  prediction below the review threshold is routed to human review; no rule
  auto-blocks a user.
- `POST /moderate/image`: accept a JPEG, PNG, or WebP multipart upload, run
  Tesseract OCR, then call the same `moderate_text` cascade.
- `visual/synthetic_samples/`: ten generated, reference-labelled OCR images
  covering French, Arabizi, Arabic, edge-positioned text, and small text.
- `visual/duplicate_detection.py` and `visual/evaluate_duplicates.py`: a second
  visual option that flags reused images with multi-scale perceptual hashing,
  evaluated on cropped, resized, and recompressed variants of five originals.
- `evaluation/results/`: reproducible model, unseen-probe, OCR,
  duplicate-detection, and latency metrics, including predictions and
  representative errors.
- `Dockerfile`: Python 3.10 image with Tesseract and its French/Arabic data.
- `data/README.md`: dataset provenance, counts, and the 240-row benchmark plus
  training-only additions.

## Project structure

```text
app/                  # FastAPI routes, cascade, rules, script detector
data/                 # Dataset, annotation guide, unseen probe, data notes
evaluation/           # Model selection/training, metrics, latency
  results/            # Generated JSON evidence (see Results index below)
examples/             # Manual demo scripts (not collected by pytest)
models/               # Trained classifier artifact
visual/               # OCR + duplicate detection, sample builders/evaluators
tests/                # Automated pytest suite
report/               # Selection test report
Dockerfile            # Python 3.10 + Tesseract image
```

`evaluation/results/*.json` and `visual/duplicate_samples/` are generated
artifacts checked in as reproducible evidence; the commands below rebuild
them. `visual/synthetic_samples/` contains the generated OCR fixtures and
reference manifest.

## How the cascade works

`POST /moderate/text` runs the moderation cascade implemented in
`app/moderation.py`:

1. **Rules first** (`app/rules.py`): high-precision scam patterns such as a
   phone number combined with a money-transfer request. If a rule matches, the
   post is labelled `scam_or_fraud`, `deciding_step` is `rule`, and
   `needs_review` is always `true` — rules never auto-block a user.
2. **ML classifier** (`evaluation/modeling.py`): word and character TF-IDF
   n-grams plus Logistic Regression predict one of the four labels and return a
   confidence score (the highest class probability).
3. **Confidence check**: if the score is at least the validation-chosen global
   threshold (0.35), the result is an automatic `model` decision. Otherwise the
   predicted label is returned with `deciding_step: "human_review"` and
   `needs_review: true`.

Images follow the same cascade after OCR: `POST /moderate/image` extracts text
with Tesseract, then calls `moderate_text`.

```mermaid
flowchart TD
    A["1. User submits text or image"] --> B{"Image?"}
    B -- "Yes" --> C["OCR extracts text"]
    B -- "No" --> D["2. Rule-based checks"]
    C --> D
    D -- "Rule matched" --> R["Human review (always required)"]
    D -- "No match" --> E["3. TF-IDF + Logistic Regression"]
    E --> F["4. Confidence / threshold check"]
    F -- "Confidence ≥ 0.35" --> G["Automatic model decision"]
    F -- "Confidence < 0.35" --> R
```

## Requirements and installation

Python 3.10+ and Tesseract 5 are required. Install Tesseract and its French and
Arabic trained data using your OS package manager (English data is also used
for Arabizi). For Debian/Ubuntu:

```bash
sudo apt-get install tesseract-ocr tesseract-ocr-fra tesseract-ocr-ara fonts-dejavu-core
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Tesseract is an external system dependency; installing the Python package
`pytesseract` alone is not sufficient. Confirm language data with
`tesseract --list-langs`.

## Train and evaluate

From the repository root, evaluate the word-only reference, the existing
word+character model, and a character-within-word variant on identical
stratified train/validation/test splits (seed 42):

```bash
python -m evaluation.evaluate_models
```

This writes `evaluation/results/model_evaluation.json`. The original 240 rows
keep a fixed stratified split (144 train, 48 validation, 48 test); the 27
training-only enrichment rows are added to the training partition (171 train),
so the held-out benchmark is unchanged. Thresholds are chosen using validation
data only: maximize automatic coverage while keeping observed validation
automatic error at or below 10%. For the selected word+character model, three
schemes were compared on validation: one global threshold (0.35, 38/48
automatic, 3 errors, selected), thresholds per predicted class
(0.30–1.00, 32/48 automatic, 1 error), and thresholds per detected writing
format (0.30–0.40, 37/48 automatic, 3 errors). The final test set is not used
for threshold or model selection. The script detector in `app/script.py` is
evaluated in the same run (267/267 correct on the dataset).

Train the selected word+character model on train+validation data, leaving the
test split unused:

```bash
python -m evaluation.train
```

Score the 48-example unseen probe with the saved model and cascade:

```bash
python -m evaluation.evaluate_unseen
```

This writes `evaluation/results/unseen_evaluation.json`.

Recreate the ten synthetic images and their reference manifest, then compare
the raw Tesseract PSM-6 baseline with preprocessing/segmentation attempts:

```bash
python -m visual.create_ocr_samples
python -m visual.evaluate_ocr
```

The OCR evaluation writes `evaluation/results/ocr_evaluation.json`. CER and
WER are averaged per image after Unicode NFC normalization and whitespace
normalization. A text detection counts as successful when OCR returns any
non-empty text; this does not imply that the text is correct.

Rebuild the duplicate-detection variants and score perceptual hashing:

```bash
python -m visual.evaluate_duplicates
```

This writes `evaluation/results/duplicate_evaluation.json`. The threshold is
the most permissive Hamming distance with no false merge on the self-made
negatives; it is currently 6 of 64 bits, and the module constant
`DUPLICATE_DISTANCE_THRESHOLD` must match it (a test enforces this).

Measure latency and write `evaluation/results/latency.json`:

```bash
python -m evaluation.measure_latency
```

## Results index

Every file in `evaluation/results/` is a generated, reproducible output kept
in the repository as evaluation evidence.

| Output | Generated by | Contents |
|---|---|---|
| `evaluation/results/model_evaluation.json` | `python -m evaluation.evaluate_models` | split sizes, script-detection check, validation threshold comparison, test metrics, confusion matrices, and out-of-fold errors |
| `evaluation/results/unseen_evaluation.json` | `python -m evaluation.evaluate_unseen` | raw-model and cascade scores on `data/unseen_test.json` (after training) |
| `evaluation/results/ocr_evaluation.json` | `python -m visual.evaluate_ocr` | per-image CER/WER and detection results on the synthetic OCR fixtures |
| `evaluation/results/duplicate_evaluation.json` | `python -m visual.evaluate_duplicates` | perceptual-hash distances, positive matches, and negative pairs |
| `evaluation/results/latency.json` | `python -m evaluation.measure_latency` | in-process text, API, and OCR latency measurements |

## Run the API

```bash
uvicorn app.main:app --reload
```

The global 0.35 threshold above is used by default. Setting
`MODERATION_CONFIDENCE_THRESHOLD` overrides it with one value for every class
without retraining (see `.env.example`). The service needs no API key or other
secrets; copy `.env.example` to `.env` only for local overrides, and `.env` is
git-ignored.

With Docker:

```bash
docker build -t bymap-moderation .
docker run -p 8000:8000 bymap-moderation
```

Text request:

```bash
curl -X POST http://127.0.0.1:8000/moderate/text \
  -H 'Content-Type: application/json' \
  -d '{"text":"Envoyez de l’argent pour recevoir un cadeau garanti."}'
```

Image request:

```bash
curl -X POST http://127.0.0.1:8000/moderate/image \
  -F 'image=@visual/synthetic_samples/01_french_poster.png'
```

The image response includes `extracted_text` and the normal moderation
response (`label`, `score`, `deciding_step`, `reason`, `needs_review`).
Unsupported formats return 415, files over 10 MB or images over 12 million
pixels return 413, malformed or text-free images return 422, and an unavailable
OCR engine returns 503. Rule matches always require human review; no rule
automatically blocks a user.

## Tests

```bash
python -m pytest -q
```

Tests cover the expanded rule families and benign look-alikes, threshold
routing, writing-format detection, OCR preprocessing, the image
endpoint's validation/error paths, an end-to-end OCR-to-moderation request,
and perceptual-hash duplicate detection. A test also checks that the service
thresholds match `evaluation/results/model_evaluation.json`. The end-to-end
OCR test requires Tesseract and its French language data. `pytest.ini`
restricts collection to `tests/`; the manual demo scripts live under
`examples/` and are not collected as tests.

## Results and limitations

### Held-out test benchmark (original 240-row dataset)

The selected word+character model was evaluated on the fixed, stratified
48-example test split, which was not used for training, model selection, or
threshold selection.

| Metric | Value |
|---|---:|
| Macro F1 | 0.8971 |
| Accuracy | 0.8958 |
| Acceptable recall | 0.9167 |
| Acceptable false-positive rate (French / Arabic / Arabizi) | 25% (1/4) / 0% (0/4) / 0% (0/4) |

With the validation-selected global 0.35 threshold, 37/48 test items were
decided automatically with 2 errors (5.4%), and the remaining 11 were routed
to human review. The expanded rules flagged 47/60 scam examples and none of
the other 207 labelled examples; rule matches always require human review.

Representative single-offer commercial posts in Arabic and Arabizi are
classified as `acceptable` above the review threshold, including the Arabic
offer `عرض اليوم / تخفيضات على زيت الزيتون` (confidence 0.50) and the Arabizi
offer `salem, 3andi promo / zit zitoun beldi / livraison disponible`
(confidence 0.37).

### Supplementary unseen probe

On the 48-example self-made probe (`data/unseen_test.json`), the raw model
scores macro F1 0.9791 (47/48; one spam post is predicted `scam_or_fraud`).
The full cascade makes 46 automatic decisions with 1 error (a rule maps that
spam post to `scam_or_fraud`) and routes 2 items to review. This probe was
authored by the same author as the training data and is not independent human
ground truth, so it is a sanity check rather than production evidence.

### Visual moderation

- **OCR**: On ten synthetic images, Arabic line recovery reduced mean CER
  from 11.22% to 3.95% and WER from 10.42% to 3.75%, with 10/10 text
  detection. For the two Arabic samples, mean CER fell from 56.10% to 19.74%;
  one Arabic offer still lost its first line, so Arabic/Derja OCR is not yet
  reliable.
- **Reused-image detection**: At a 6/64-bit threshold, 30/30 cropped,
  resized, or recompressed variants of five posters matched their originals,
  while 0/490 distinct-image pairs were merged (closest distinct pair: 7
  bits). The one-bit separation margin means the hash is a review signal, not
  proof of abuse.
- **Latency**: Text moderation takes about 7.4 ms p95 in-process and 13.1 ms
  p95 through the API; OCR takes about 6.0–6.3 s per image on a single CPU.
  Image moderation should be queued asynchronously in production.

### Limitations

- Validation contains only 48 items, so the margin between threshold schemes
  is not statistically meaningful; thresholds should be re-estimated as
  validation data grows.
- The script detector is a transparent heuristic: it is 267/267 correct on
  the dataset, but mixed-script text or Latin brand names containing digits
  can be misclassified.
- The dataset is synthetic, small, and templated, including the training-only
  additions. Automated checks cannot confirm that every label or Tunisian
  Derja/Arabizi phrase is natural; native-speaker review is recommended before
  real-world use.
- Confidence scores are not calibrated, and the classifier is intended as a
  triage signal rather than an autonomous enforcement decision.
- OCR was tested only on clean, high-contrast generated images; noisy
  backgrounds, mixed scripts, unusual fonts, and real camera photos remain
  unvalidated and may fail silently.
- Reused-image detection was evaluated on five synthetic posters with heavy
  transforms and one-bit separation; templates, logos, rotations, flips, and
  overlays were not covered.

See the [evaluation report](report/selection-test-report.md) for full
per-image results, error analysis, and the detailed threshold comparison.