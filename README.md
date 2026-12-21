# ByMap multilingual moderation

A small FastAPI service that moderates French, Arabic/Derja, and Arabizi text
with a rule → TF-IDF classifier → human-review cascade. An OCR endpoint
extracts image text and sends it through the same moderation function.

## What is included

- `data/dataset.csv`: 240 synthetic, anonymized examples using the required
  `id,text,format,label` schema. There are 60 examples per label and 80 per
  writing format (20 in each label/format cell). No external corpus or user
  data is used. See [the annotation guide](data/annotation_guide.md).
- `app/rules.py`, `app/moderation.py`: suspicious-pattern rules, the existing
  word/character TF-IDF + Logistic Regression pipeline, and a 0.35 confidence
  threshold for human review.
- `POST /moderate/text`: classify submitted text.
- `POST /moderate/image`: accept a JPEG, PNG, or WebP multipart upload, run
  Tesseract OCR, then call the same `moderate_text` cascade.
- `visual/synthetic_samples/`: ten generated, reference-labelled OCR images
  covering French, Arabizi, Arabic, edge-positioned text, and small text.
- `evaluation/results/`: reproducible model and OCR metrics, including
  predictions and representative errors.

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

This writes `evaluation/results/model_evaluation.json`. The threshold is chosen
using validation data only: maximize automatic coverage while keeping observed
validation automatic error at or below 10%. The final test set is not used for
threshold or model selection.

Train the retained word+character model on train+validation data, leaving the
test split unused:

```bash
python -m evaluation.train
```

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

## Run the API

```bash
uvicorn app.main:app --reload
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

Tests cover rule and model behavior, threshold-based review, OCR preprocessing,
the image endpoint's validation/error paths, and an end-to-end OCR-to-moderation
request. The end-to-end OCR test requires Tesseract and its French language
data.

## Results and limitations

On the fixed 48-example test split, the retained model has macro F1 0.8513 and
accuracy 0.8542. French acceptable-content false positives are high (3/4 in
this small test slice); this is not production-ready. At the validation-chosen
0.35 threshold, 36/48 test items were automatic and one automatic error was
observed; the other 12 require review.

On ten simple synthetic OCR images, Arabic line recovery reduced mean CER from
11.22% to 3.95% and WER from 10.42% to 3.75%; detection remained 100%. For the
two Arabic samples, mean CER fell from 56.10% to 19.74%. One Arabic offer still
lost its first line, so OCR is not yet reliable for Arabic/Derja. These results
are a small smoke-test, not evidence of production accuracy. See the
[evaluation report](report/selection-test-report.md) for per-image results,
errors, and limitations.