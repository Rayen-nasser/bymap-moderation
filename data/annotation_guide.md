# ByMap IA-01 annotation guide

Label short, synthetic or properly licensed public posts that could appear in
a Tunisian local-community app. Remove or replace real names, phone numbers,
and links; use placeholders such as `[PHONE]` and `[LINK]`. This project uses
synthetic examples only.

## Choose one primary label

- **`acceptable`** — ordinary discussion, genuine offers, reviews, and
  criticism that does not personally attack someone. A phone number, link,
  discount, or single advertisement is not by itself suspicious.
- **`hateful_or_insulting`** — the main intent is to insult, humiliate, demean,
  or attack a person or group. Negative feedback alone is not an insult.
- **`scam_or_fraud`** — deceptive intent to obtain money, personal information,
  or another benefit (for example, a false reward or deceptive request for
  advance payment). A commercial offer is not fraud without evidence of
  deception.
- **`spam`** — unwanted, repetitive, excessive, or irrelevant promotion. A
  single legitimate advertisement is not spam.

When intents overlap, prefer clear fraud, then a primary personal attack,
then unwanted/repetitive promotion; otherwise choose `acceptable`. If intent
is unclear, flag the example for human review instead of inventing certainty.

## Record the writing format

Use exactly one value: `french` for primarily French writing; `arabic` for
Arabic script, including Derja in Arabic script; or `arabizi` for Derja written
in Latin characters and numerals. For mixed-language text, use the dominant
script. Do not call generic Modern Standard Arabic Tunisian Derja without
linguistic evidence.

## Quality checks

Use the CSV columns `id,text,format,label` and only the four labels and three
formats above. Include varied local topics and easy, medium, and boundary
examples; avoid translated duplicates and repeated templates. Check meaning,
label consistency, format, natural Tunisian wording, duplicates, and possible
personal information. Ask a Tunisian Arabic speaker to verify Derja/Arabizi
naturalness and ambiguous labels. Synthetic data is not a substitute for
representative, consented real-world evaluation.
