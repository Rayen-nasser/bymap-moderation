# ByMap IA-01 selection test — multilingual moderation

## 1. Scope and existing work

This submission implements the required small moderation service, not a
production moderation platform. The repository already contained a 240-row
four-class dataset, annotation guidance, a rule engine, a FastAPI text route,
and a TF-IDF/Logistic Regression classifier. It also had a Tesseract OCR
prototype, but OCR was not connected to the API and there was no reproducible
OCR scorecard.

The original ByMap assignment requires the dataset, decision cascade, text
endpoint, reproducible evaluation, one visual option, and a README/report. The
OCR option was retained; optional AI-image detection, perceptual hashing,
Docker, and latency experiments were left out to respect the expected 1.5–2
days of work.

## 2. Changes made

- Added `POST /moderate/image`. It accepts JPEG, PNG, and WebP multipart
  uploads, extracts text, then calls the same `moderate_text` function used by
  `POST /moderate/text`. It returns extracted text and the normal moderation
  fields. Empty OCR results and malformed images return 422, unsupported
  formats 415, size/pixel-limit violations 413, and Tesseract failures 503.
  Uploads are limited to 10 MB and 12 million decoded pixels.
- Extended OCR to attempt orientation detection, raw PSM 6, three grayscale
  preprocessing variants, and PSM 3/6/11. Text is grouped into lines. A raw
  image attempt is retained because preprocessing alone degraded one
  edge-positioned Arabizi sample. The confidence score is Tesseract's word
  confidence, not a calibrated probability of correct transcription.
- Reproduced the model comparison on a stratified 60/20/20 train/validation/
  test split. Compared word TF-IDF, the existing word+character model, and a
  word+`char_wb` candidate. The existing model was retained: no meaningful
  improvement was established. The training command fits only train+validation
  data; it does not fit the held-out test set.
- Selected the human-review threshold using validation data only. With a
  predeclared maximum 10% observed automatic error rate, threshold 0.35
  automated 36/48 validation items with 3 errors (8.3%). Threshold 0.30
  automated 45/48 but had 9 errors (20%); 0.40 automated only 17/48 with no
  observed errors. The service uses 0.35. This small validation sample does
  not establish a production-safe risk level.
- Added one narrow Arabic/Derja rule for the combination of upfront transfer,
  refusal to meet, and shipping. It labels the post `scam_or_fraud` and still
  requires human review; rule matches never block a user.
- Added ten generated OCR fixtures and reference text, evaluation scripts,
  API/OCR/cascade tests, installation instructions, and this report.

## 3. Dataset audit

The CSV has the required `id,text,format,label` schema and exactly 240 rows.
Each label has 60 examples; each writing format has 80, with 20 examples in
every label/format cell. Automated checks found no missing fields, duplicate
IDs, exact or normalized duplicate texts, invalid labels/formats, or raw
phone-number/URL patterns. Contact details use placeholders such as `[PHONE]`
and `[LINK]`. No external corpus or user data was used.

The dataset was not rewritten. Automated checks cannot determine whether every
label is semantically correct or whether every Tunisian Derja/Arabizi phrase
is natural. A Tunisian Arabic speaker should review the language and
borderline labels before any real-world use. Similar promotional templates
and synthetic data are limitations, even without exact duplicate strings.

## 4. Model evaluation

The split is fixed (seed 42), stratified by label × format, and has 144 train,
48 validation, and 48 test examples. Model and threshold selection use
validation only. All three variants were fit and tested on the same partitions.

| Variant | Test macro F1 | Test accuracy |
|---|---:|---:|
| Word TF-IDF reference | 0.8514 | 0.8542 |
| Existing word + character TF-IDF | 0.8513 | 0.8542 |
| Word + `char_wb` candidate | 0.8513 | 0.8542 |

Validation selection prioritizes the highest minimum macro F1 across the
three formats, then overall macro F1. The existing word+character pipeline
was retained; the measured difference does not justify a model change.

### Per-class test results

| True class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| acceptable | 0.7273 | 0.6667 | 0.6957 | 12 |
| hateful_or_insulting | 0.9231 | 1.0000 | 0.9600 | 12 |
| scam_or_fraud | 0.8462 | 0.9167 | 0.8800 | 12 |
| spam | 0.9091 | 0.8333 | 0.8696 | 12 |

**Overall test macro F1: 0.8513.** Confusion matrix (rows are true labels,
columns are predictions; order `acceptable`, `hateful_or_insulting`,
`scam_or_fraud`, `spam`):

|  | acceptable | hateful/insulting | scam/fraud | spam |
|---|---:|---:|---:|---:|
| acceptable | 8 | 1 | 2 | 1 |
| hateful/insulting | 0 | 12 | 0 | 0 |
| scam/fraud | 1 | 0 | 11 | 0 |
| spam | 2 | 0 | 0 | 10 |

| Format | Macro F1 | Acceptable false-positive rate |
|---|---:|---:|
| French | 0.7667 | 3/4 = 75% |
| Arabic | 0.8786 | 0/4 = 0% |
| Arabizi | 0.8740 | 1/4 = 25% |

These format-specific rates have only four acceptable test examples per
format, so they are highly uncertain. At the selected 0.35 threshold, the
test split had 36 automatic decisions, 12 human reviews, and one error among
the automatic decisions (2.8%). Six of the seven raw classifier errors were
below threshold and routed to review. These are observed counts, not a
guarantee of future performance.

### Ten representative out-of-fold errors

The following are ten examples from five-fold out-of-fold diagnostics, not ten
additional final-test errors. Each item was predicted by a model that did not
train on that row. The full error list and confidence values are in
`evaluation/results/model_evaluation.json`.

| ID / format | Expected → predicted | Error interpretation |
|---|---|---|
| 3 / French | acceptable → spam | Genuine tutoring offer; ad wording and `[PHONE]` resemble promotion. |
| 4 / Arabic | acceptable → scam | Ordinary bicycle listing; price/contact details are not evidence of fraud. |
| 27 / Arabic | acceptable → spam | Positive restaurant recommendation; enthusiastic wording looks promotional. |
| 48 / Arabic | acceptable → spam | Time-limited clothing discount; the model overflags a legitimate offer. |
| 53 / French | acceptable → spam | Tailor/service advertisement mistaken for unwanted repetition. |
| 54 / Arabic | scam → acceptable | Advance transfer, refusal to meet, and postal shipment were missed; the added rule now routes this combination to human review. |
| 65 / French | acceptable → scam | Negative service criticism misread as fraud; criticism is not deceptive intent. |
| 66 / Arabic | spam → hateful/insulting | Repeated honey promotion plus emoji confused the model. |
| 70 / Arabic | spam → acceptable | Repeated driving-school promotion was treated as an ordinary post. |
| 77 / French | acceptable → scam | A legitimate free-delivery offer with `[PHONE]` was overflagged. |

The most urgent weakness is false positives on acceptable advertisements and
complaints, especially French. The current model should be a triage signal,
not an autonomous enforcement decision.

## 5. OCR evaluation

Ten reference-labelled images were generated locally: five French, three
Arabizi, and two Arabic; they include simple posters, small text, varied
background colours, and edge-positioned text. The baseline is raw Tesseract
with PSM 6. The evaluated path tries raw PSM 6 plus grayscale/contrast/
threshold preprocessing and PSM 3/6/11, choosing the result with the highest
mean word confidence. CER/WER are per-image edit rates after NFC and
whitespace normalization. “Detection” means non-empty output, not correct
recognition.

| Writing format | Images | Baseline CER / WER | Evaluated CER / WER | Detection |
|---|---:|---:|---:|---:|
| French | 5 | 0.00 / 0.00 | 0.00 / 0.00 | 5/5 |
| Arabizi | 3 | 0.00 / 0.00 | 0.00 / 0.00 | 3/3 |
| Arabic | 2 | 0.5610 / 0.5208 | 0.1974 / 0.1875 | 2/2 |
| **All** | **10** | **0.1122 / 0.1042** | **0.0395 / 0.0375** | **10/10** |

Example success: the French poster reference “PROMOTION Huile d'olive locale
Livraison a Sidi Bouzid” was fully recovered. Example failure: Arabic reference
“عرض اليوم تخفيضات على زيت الزيتون” returned only “عرض اليوم” in the baseline.
An Arabic-specific Otsu row projection and PSM-11 line crop recovered the full
poster line, reducing that sample's CER from 72.7% to 0%. Another Arabic offer
still lost its first line; its CER remains 39.5%. During development,
preprocessing-only OCR also misread edge-positioned Arabizi “7aja” as “7313”;
the raw-image fallback restored it. On this small synthetic set, Arabic
line recovery reduced mean CER from 11.22% to 3.95%, while the clean French and
Arabizi samples were unchanged.

These ten clean, high-contrast, generated images are not representative of
complex real photos. PaddleOCR was not benchmarked. RTL/Derja OCR, noisy
backgrounds, mixed scripts, unusual fonts, and genuine camera photos remain
unvalidated and may fail silently with plausible-looking text.

## 6. Tests, run commands, and remaining work

The final local test run passed **28 tests, 0 failed**. It covers the text API,
rules, threshold-to-review behavior, OCR preprocessing, invalid/unsupported/
empty/oversized image cases, OCR failure handling, real French/Arabic/Arabizi
OCR samples, and one real local French-image OCR-to-moderation request. Two
dependency deprecation warnings were emitted by the installed
FastAPI/Starlette/httpx stack.

```bash
python -m pip install -r requirements.txt
python -m evaluation.evaluate_models
python -m evaluation.train
python -m visual.create_ocr_samples
python -m visual.evaluate_ocr
python -m pytest -q
uvicorn app.main:app --reload
```

Remaining required-quality work is broader native-speaker review and a larger,
less templated test corpus. OCR needs diverse real-world but licensed/self-made
images and a language/script-specific evaluation. Confidence scores are not
calibrated. Optional assignment extensions (AI-generated-image detection,
perceptual-hash duplicate detection, Docker, and latency measurement) were not
implemented.