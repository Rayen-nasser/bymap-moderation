# Data notes

All data in this directory is self-made and synthetic. No external corpus,
scraped posts, or real user data is used.

## `dataset.csv`

Schema: `id,text,format,label`.

| Field | Values |
|---|---|
| `format` | `french`, `arabic`, `arabizi` |
| `label` | `acceptable`, `hateful_or_insulting`, `scam_or_fraud`, `spam` |

The file has **267 rows**:

- **Original 240-row benchmark** (`id` 1–240): 60 examples per label, 80 per
  writing format, and 20 in every label × format cell. This is the fixed
  seed-42 evaluation benchmark (144 train / 48 validation / 48 test), as
  required by the assignment.
- **27 training-only additions** (`id` 241–267): 24 legitimate single-offer
  commercial examples (8 French, 8 Arabic, 8 Arabizi), 2 additional Arabic
  acceptable olive-oil offers, and 1 repeatedly posted Arabic olive-oil
  promotion labelled `spam`. These rows were added to improve the
  acceptable-versus-spam boundary for legitimate advertisements. They are
  included in the training partition only, so the held-out benchmark remains
  unchanged.

Current totals:

- Labels: 86 `acceptable`, 60 `hateful_or_insulting`, 60 `scam_or_fraud`,
  61 `spam`
- Formats: 91 Arabic, 88 French, 88 Arabizi

Contact details use placeholders such as `[PHONE]` and `[LINK]`. Labels are
synthetic and should be reviewed by a native Tunisian Arabic/Derja speaker
before real-world use. See [the annotation guide](annotation_guide.md) for the
labelling rules.

## `unseen_test.json`

A balanced 48-example self-made probe (4 examples per label × format cell,
IDs `U001`–`U048`). It was authored after training and is never used for
training, validation, threshold selection, or the held-out test split. Score
it with:

```bash
python -m evaluation.evaluate_unseen
```

The probe labels are not independent human ground truth; treat the result as
a sanity check rather than production evidence.
