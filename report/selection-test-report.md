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
OCR option was retained. Two optional extensions were also implemented: both
visual options (OCR plus perceptual-hash reuse detection) and a Dockerfile with
a measured latency budget. AI-generated-image detection was left out to respect
the expected 1.5–2 days of work.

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
- Added 27 self-made rows (IDs 241–267) as training-only enrichment: 24
  legitimate single-offer commercial examples (8 French, 8 Arabic, 8
  Arabizi), then 2 Arabic acceptable olive-oil offers and 1 repeatedly posted
  Arabic olive-oil promotion labelled spam. The first 24 followed the
  approved Option 1 for the false positive on an olive-oil promotion that
  combined `promo`, `livraison`, and a price. The last three addressed a
  second reported output where the Arabic OCR text `عرض اليوم / تخفيضات على
  زيت الزيتون` was predicted spam; the contrastive spam row preserves the
  repetition boundary. The original 240 rows were left untouched and keep the
  fixed evaluation split; the 27 additions are used in training only, so the
  held-out test benchmark is unchanged.
- Reproduced the model comparison on the fixed stratified 60/20/20
  train/validation/test split of the original 240 rows (144/48/48), with the
  27 enrichment rows added to the training partition (171/48/48). Compared
  word TF-IDF, the word+character model, and a word+`char_wb` candidate.
  Validation prioritizes the highest minimum macro F1 across the three
  writing formats, then overall macro F1. All three tied on minimum format
  F1 at 0.8056, so the higher overall validation macro F1 selected the
  word+character model (0.8781 vs 0.8569 for the others). The training
  command fits only train+validation data; it does not fit the held-out test
  set.
- Added a transparent writing-format detector (`app/script.py`) and compared
  three review-threshold schemes on validation data only: one global
  threshold, thresholds per predicted class, and thresholds per detected
  writing format. With the predeclared cap of 10% observed automatic error,
  the global 0.35 threshold was selected: it automated 38/48 validation items
  with 3 errors (7.9%), versus 32/48 with 1 error for per-class thresholds
  and 37/48 with 3 errors for per-script thresholds. The service applies 0.35
  uniformly to every class. Thresholds were never fitted to the test set.
- Expanded the rule engine into high-precision families covering money
  requests plus promised rewards, verification-code requests, advance payment
  plus refused meeting plus shipping, blocked parcel / delivery fees,
  card-data or credential requests, prize/refund plus payment or data,
  upfront payment before seeing an item, and impersonated authorities. On the
  267 labelled rows the rules flag 47/60 scam examples and 0/207 examples of
  other labels; these are in-sample rule counts, not held-out model
  performance. A match labels the post `scam_or_fraud` and still requires
  human review; rule matches never block a user.
- Added ten generated OCR fixtures and reference text, evaluation scripts,
  API/OCR/cascade tests, installation instructions, and this report.
- Added reused-image detection (`visual/duplicate_detection.py`) using
  multi-scale difference hashing: a 64-bit dHash of the full image and of two
  central crops (90% and 80%). Two images are compared by the smallest Hamming
  distance over all hash pairs. `visual/evaluate_duplicates.py` rebuilds 30
  cropped, resized, and recompressed variants from five originals and sweeps
  thresholds; the measured threshold is 6/64 bits.
- Made the review threshold overridable with
  `MODERATION_CONFIDENCE_THRESHOLD` (one value applied to every class; the
  default is the validation-chosen global 0.35 threshold) and documented it
  in `.env.example`. No secret is required by the service.
- Added `data/unseen_test.json`, a balanced 48-example self-made probe (4 per
  label × format cell), and `evaluation/evaluate_unseen.py`, which scores the
  raw model and full cascade and writes
  `evaluation/results/unseen_evaluation.json`. The probe was not used for
  training, validation, threshold selection, or the held-out test split. On
  it the raw model currently scores 47/48 (macro F1 0.9791; one spam post is
  predicted `scam_or_fraud`) and the cascade makes 46 automatic decisions
  with 1 rule error and 2 reviews.
- Added a Dockerfile (Python 3.10 slim, Tesseract with French and Arabic data,
  non-root user, healthcheck) and `.dockerignore`.
- Added `evaluation/measure_latency.py`, which reports in-process cascade,
  API, and OCR latency in `evaluation/results/latency.json`.

## 3. Dataset audit

The CSV has the required `id,text,format,label` schema and 267 rows: the
original balanced 240-row benchmark (60 examples per label, 80 per writing
format, 20 in every label/format cell) plus 27 appended training-only rows
(IDs 241–267): 24 legitimate commercial acceptable examples (8 per writing
format), 2 targeted Arabic acceptable olive-oil offers, and 1 repeated
Arabic olive-oil promotion labelled spam. The resulting label counts are 86
acceptable, 60 hateful/insulting, 60 scam/fraud, and 61 spam; formats are 91
Arabic, 88 French, and 88 Arabizi. Automated checks found no missing fields,
duplicate IDs, exact or normalized duplicate texts, invalid labels/formats,
or raw phone-number/URL patterns. All 27 additions match no scam rule and are
detected as their stated format; the script detector is 267/267 on the full
CSV. Contact details use placeholders such as `[PHONE]` and `[LINK]`. No
external corpus or user data was used.

The original 240 rows were not rewritten; the 27 examples were appended.
Automated checks cannot determine whether every label is semantically correct
or whether every Tunisian Derja/Arabizi phrase is natural. A Tunisian Arabic
speaker should review the language, the added examples, and borderline
labels before any real-world use. Similar promotional templates and synthetic
data are limitations, even without exact duplicate strings.

## 4. Model evaluation

The split is fixed (seed 42), stratified by label × format, and keeps the
original 144 train, 48 validation, and 48 test examples. The 27 enrichment
rows are present only in the training partition (171 train total). Model and
threshold selection use validation only. All three variants were fit and
tested on the same partitions.

| Variant | Test macro F1 | Test accuracy |
|---|---:|---:|
| Word TF-IDF reference | 0.8955 | 0.8958 |
| Word + character TF-IDF (selected) | 0.8971 | 0.8958 |
| Word + `char_wb` | 0.9179 | 0.9167 |

Validation selection prioritizes the highest minimum macro F1 across the
three formats, then overall macro F1. On validation, all three variants tied
on minimum format F1 at 0.8056; the word+character model had the highest
overall validation macro F1 (0.8781 vs 0.8569 for word-only and
word+`char_wb`), so it was selected. The test table is reported for all
variants; selection used validation only, so the higher test score of
`char_wb` was not used to change the choice.

### Per-class test results

| True class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| acceptable | 0.7333 | 0.9167 | 0.8148 | 12 |
| hateful_or_insulting | 0.9231 | 1.0000 | 0.9600 | 12 |
| scam_or_fraud | 1.0000 | 0.9167 | 0.9565 | 12 |
| spam | 1.0000 | 0.7500 | 0.8571 | 12 |

**Overall test macro F1: 0.8971.** Confusion matrix (rows are true labels,
columns are predictions; order `acceptable`, `hateful_or_insulting`,
`scam_or_fraud`, `spam`):

|  | acceptable | hateful/insulting | scam/fraud | spam |
|---|---:|---:|---:|---:|
| acceptable | 11 | 1 | 0 | 0 |
| hateful/insulting | 0 | 12 | 0 | 0 |
| scam/fraud | 1 | 0 | 11 | 0 |
| spam | 3 | 0 | 0 | 9 |

| Format | Macro F1 | Acceptable false-positive rate |
|---|---:|---:|
| French | 0.9365 | 1/4 = 25% |
| Arabic | 0.8128 | 0/4 = 0% |
| Arabizi | 0.9365 | 0/4 = 0% |

These format-specific rates have only four acceptable test examples per
format, so they are highly uncertain.

### Threshold scheme comparison

`app/script.py` assigns French (no Arabic script and no Arabizi-only marker),
Arabic (any Arabic-script character), or Arabizi (Latin token mixing letters
and digits, or at least two Derja function words). It recovered 267/267
dataset formats (91 Arabic, 88 French, 88 Arabizi). It is a transparent
heuristic, not a language model: unseen mixed-script text or French brands
containing digits could be misdetected.

Thresholds were swept on validation only and selected to maximize automatic
coverage subject to observed automatic error at or below 10%. All three
schemes met the cap on validation:

| Scheme (word+character model) | Validation thresholds | Val. automatic | Val. auto errors | Test automatic | Test auto errors |
|---|---|---:|---:|---:|---:|
| Global (selected) | 0.35 | 38/48 (79%) | 3 (7.9%) | 37/48 | 2 (5.4%) |
| Per predicted class | acceptable 1.00, hateful 0.30, scam 0.30, spam 0.30 | 32/48 (67%) | 1 (3.1%) | 33/48 | 1 (3.0%) |
| Per detected script | French 0.35, Arabic 0.40, Arabizi 0.30 | 37/48 (77%) | 3 (8.1%) | 36/48 | 1 (2.8%) |

The global scheme was selected because it automated the most validation items
within the predeclared error cap. The margin is small: validation has only 48
items, and the per-script subsets have about 16 items each, so these
differences are not statistically meaningful. With the chosen global
threshold, the 48-item test split had 37 automatic decisions, 11 reviews, and
2 automatic errors (5.4%); 3 of the 5 raw classifier errors were below
threshold and routed to review. By detected script, automatic test decisions
were French 11/16 (0 errors), Arabic 13/16 (2 errors), and Arabizi 13/16
(0 errors). These are observed counts, not a guarantee of future performance;
thresholds should be re-estimated as validation data grows.

As a smoke test of the targeted enrichment, the reported Arabic olive-oil
offer (`عرض اليوم / تخفيضات على زيت الزيتون`) is now predicted `acceptable`
with confidence 0.495 and is a model decision above the 0.35 threshold. The
earlier Arabizi olive-oil text (`salem, 3andi promo / zit zitoun beldi /
livraison disponible`) also remains `acceptable` at 0.374; the poster OCR
text `PROMOTION / Huile d'olive locale / Livraison a Sidi Bouzid` is
`acceptable` at 0.436 in the final model's local check.

### Supplementary unseen probe

The 48-example self-made probe (`data/unseen_test.json`) has not been used for
training, validation, threshold selection, or the test split. On it, the raw
model scores 47/48 (macro F1 0.9791): one spam post (U046) is predicted
`scam_or_fraud`. The full cascade makes 46 automatic decisions (36 model, 10
rule) with 1 automatic error, because a rule labels that spam post as
`scam_or_fraud`; the other 2 items go to human review. This probe is authored
by the same author as the synthetic dataset, so it is a sanity check, not
independent evidence of generalization.

### Representative out-of-fold errors

The following are ten of the 18 examples from five-fold out-of-fold
diagnostics, not additional final-test errors. Each item was predicted by a
model that did not train on that row. The full error list and confidence
values are in `evaluation/results/model_evaluation.json`.

| ID / format | Expected → predicted | Error interpretation |
|---|---|---|
| 16 / Arabic | spam → acceptable | Repeated olive-oil promotion was treated as a single legitimate offer. |
| 54 / Arabic | scam → acceptable | Advance transfer, refusal to meet, and postal shipment were missed; the rule now routes this combination to human review. |
| 65 / French | acceptable → scam | Negative service criticism misread as fraud; criticism is not deceptive intent. |
| 66 / Arabic | spam → hateful/insulting | Repeated honey promotion plus emoji confused the model. |
| 81 / French | hateful/insulting → acceptable | A personal insult was treated as benign opinion. |
| 140 / Arabic | spam → acceptable | Repeated diet-meal advertising was confused with a normal recommendation. |
| 169 / French | spam → acceptable | Repeated painting-service reminder was not recognized as repetitive promotion. |
| 188 / Arabizi | scam → acceptable | Impersonated electricity-company debt message was missed by the model. |
| 200 / Arabic | acceptable → scam | Ordinary apartment search with a budget was overflagged as fraud. |
| 249 / Arabic | acceptable → spam | Legitimate mountain-honey sale was mistaken for spam. |

The most urgent weakness is the boundary between acceptable ads/complaints
and spam/scam, especially in Arabic. The current model should be a triage
signal, not an autonomous enforcement decision.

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

## 5b. Reused-image detection (second visual option)

The extension to build both visual options is addressed by perceptual hashing
(`visual/duplicate_detection.py`, no extra dependency beyond Pillow/NumPy). Each
image is summarized by three 64-bit difference hashes (dHash): the full image
and central crops covering 90% and 80% of each dimension. Two images are
compared by the smallest Hamming distance across the hash pairs, so a border
crop of one image can still align with the full hash of the other.

`python -m visual.evaluate_duplicates` rebuilds a small self-made set from five
existing poster originals: 30 variants (JPEG recompression at quality 30 and
10, 0.5× and 1.5× resize, 8% border crop, and 20% brightness increase) plus 490
negative pairs drawn from images of different originals. Results at the chosen
threshold of **6 of 64 bits**:

| Variant | Mean / max distance | Matched at threshold 6 |
|---|---:|---:|
| JPEG quality 30, JPEG quality 10, 0.5× and 1.5× resize | 0.0 / 0 | 20/20 |
| 8% border crop | 3.2 / 6 | 5/5 |
| 20% brighter | 2.6 / 5 | 5/5 |
| **All positives** | — | **30/30 (100%)** |
| **Distinct-image negatives** | 20.65 / **min 7** | **0/490 merged (0%)** |

Threshold 6 is the most permissive threshold with zero observed false merges:
at 5 it keeps 29/30 positives, while 7 merges one distinct-image pair. The
separation is real on this set but the margin is only one bit, and JPEG
recompression, resizing, and moderate crops are all far below the threshold
(0–6) while distinct posters sit mostly at 7–35. This is a triage signal for a
moderator ("this image was already seen"), not proof of abuse or grounds for
automatic removal.

Limitations: only five text-heavy synthetic posters were tested. Images that
share a template, logo, or similar layout but differ in details may fall below
the threshold and be merged; heavy crops, rotations, flips, overlays, or
watermarks were not evaluated, and a 64-bit hash gives only coarse tolerance.
A production deployment would add more originals and confirmed non-duplicates,
and would store hashes of confirmed scam images rather than scanning pairs.

## 5c. Latency

`python -m evaluation.measure_latency` timed the service on a WSL2 Linux
machine (Python 3.10, single process, no GPU):

| Path | Requests | Mean | p95 | Proposed target |
|---|---:|---:|---:|---:|
| Text cascade in-process (`moderate_text`) | 267 | 4.7 ms | 7.4 ms | ≤ 100 ms |
| `POST /moderate/text` via TestClient | 30 | 10.7 ms | 13.1 ms | ≤ 100 ms |
| OCR per image (`POST /moderate/image`) | 2 | 6.0–6.3 s | — | ≤ 15 s |

Text moderation is comfortably synchronous. Image moderation is not: the
evaluated OCR tries ten preprocessing/PSM configurations per image, so the
endpoint should be asynchronous (upload returns a job id, a worker writes the
result) before real traffic. Latency numbers are machine-specific and are
indicative only.

## 6. Tests, run commands, and remaining work

The final local test run passed **49 tests, 0 failed**. It covers the text API,
expanded rules and benign look-alikes, global threshold routing, writing-
format detection, OCR preprocessing, invalid/unsupported/empty/oversized image
cases, OCR failure handling, real French/Arabic/Arabizi OCR samples, one real
local French-image OCR-to-moderation request, and the perceptual-hash module
(identical, cropped, compressed, distinct, and invalid inputs, plus checks
that the code constants match the measured duplicate threshold and the
validation-selected model thresholds). Two dependency deprecation warnings
were emitted by the installed FastAPI/Starlette/httpx stack.

```bash
python -m pip install -r requirements.txt
python -m evaluation.evaluate_models
python -m evaluation.train
python -m evaluation.evaluate_unseen
python -m visual.create_ocr_samples
python -m visual.evaluate_ocr
python -m visual.evaluate_duplicates
python -m evaluation.measure_latency
python -m pytest -q
uvicorn app.main:app --reload
```

With Docker: `docker build -t bymap-moderation .` then
`docker run -p 8000:8000 bymap-moderation`.

**Use of AI**: AI assistants were used to scaffold the FastAPI image route, the
OCR evaluation and duplicate-detection scripts, the script detector and
threshold comparison, the expanded rule families, the appended
commercial/correction training examples, the unseen-probe evaluator, the
Dockerfile, and to help structure this report and the annotation guide. Every
metric in this report was
produced by running the committed scripts, and each design choice (thresholds,
model variant, rules, hash scheme, error handling) is explained above and can
be defended in the interview.

Remaining required-quality work is broader native-speaker review of the data,
including the appended commercial examples, and a larger, less templated test
corpus. OCR needs diverse real-world but licensed/self-made images and a
language/script-specific evaluation. Confidence scores are not calibrated. The
perceptual-hash threshold rests on five originals with a one-bit separation
margin and needs more confirmed duplicates and non-duplicates. The image
endpoint should be moved to an asynchronous worker before production use, and
AI-generated-image detection was not attempted.