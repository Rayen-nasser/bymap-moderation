# ByMap IA-01 - Annotation Guide

## 1. Objective

This guide defines how to annotate short user-generated posts
for a multilingual content moderation dataset.

The dataset represents content that could appear in a Tunisian
local community application.

All examples must be synthetic or properly licensed public data.
Never include real personal information.

## 2. Moderation labels

Each post must receive exactly one primary label.

| Label | Definition |
|---|---|
| acceptable | Legitimate content, normal discussion, genuine offers, or criticism without personal attacks. |
| hateful_or_insulting | Content whose main purpose is to insult, demean, or express hatred toward a person or group. |
| scam_or_fraud | Deceptive content intended to obtain money, personal information, or another benefit. |
| spam | Unwanted, repetitive, or excessive promotional content without clear fraudulent intent. |

## 3. Detailed annotation rules

### 3.1 Acceptable

Use acceptable for:
- Normal discussions and questions.
- Genuine advertisements and discounts.
- Recommendations and reviews.
- Negative opinions that do not insult someone.
- Posts containing contact information without evidence of fraud.

Example:
"Le magasin est fermé aujourd'hui."

### 3.2 Hateful or insulting

Use hateful_or_insulting for:
- Direct personal insults.
- Humiliating or demeaning language.
- Attacks against a person or group.

Important distinction:
Negative criticism is not automatically an insult.

Example:
"Votre service est lent et doit être amélioré."
Label: acceptable.

### 3.3 Scam or fraud

Use scam_or_fraud when the message contains clear deceptive intent, such as:
- False promises of guaranteed rewards.
- Deceptive requests for money.
- Attempts to obtain personal information through deception.
- Impersonation intended to obtain an unfair benefit.

Important distinction:
A phone number, link, discount, or commercial offer alone
does not prove fraud.

Example:
"Envoyez de l'argent pour recevoir un cadeau garanti."
Label: scam_or_fraud.

### 3.4 Spam

Use spam for:
- Repeated promotional messages.
- Excessive advertising.
- Irrelevant promotional content.
- Unwanted repeated calls to buy or click.

Important distinction:
A single legitimate advertisement is not automatically spam.

Example:
"PROMO ! Achetez maintenant ! PROMO ! Achetez maintenant !"
Label: spam.

## 4. Overlapping categories

When a post appears to match multiple categories,
assign the label representing its main intent.

Use this decision policy:

1. Clear deceptive or fraudulent intent:
   scam_or_fraud.
2. Main purpose is an insult or attack:
   hateful_or_insulting.
3. Main purpose is unwanted or repetitive promotion:
   spam.
4. Otherwise:
   acceptable.

If the intention cannot be determined confidently,
mark the example as ambiguous for review.

This priority policy is an annotation convention,
not a claim that categories can never overlap.

## 5. Writing formats

Each example must have one format value:

- french: primarily French writing.
- arabic: Arabic or Tunisian Derja written in Arabic script.
- arabizi: Tunisian Derja written with Latin characters and numbers.

For mixed-language posts, use the dominant writing format.

Do not classify generic Modern Standard Arabic as Tunisian
Derja unless the wording supports that interpretation.

## 6. Dataset diversity

Include examples involving:
- Local shops and businesses.
- Services and offers.
- Places and community discussions.
- Reviews and complaints.
- Promotions and advertisements.
- Suspicious messages and deceptive offers.

Include easy, medium, and difficult examples.

Difficult examples should test the boundary between categories.
For example:
- A legitimate advertisement containing a phone number.
- A negative review that is not an insult.
- A polite but deceptive offer.
- Repeated promotion without clear fraud.

Avoid translated duplicates and repeated sentence templates.

## 7. Dataset structure

Required columns:

| Column | Description |
|---|---|
| id | Unique integer identifier |
| text | Original post |
| format | french, arabic, or arabizi |
| label | One of the four moderation labels |

Optional annotation metadata:

| Column | Description |
|---|---|
| difficulty | easy, medium, or hard |
| topic | Main subject of the post |
| ambiguous | Whether human review is recommended |
| has_phone_or_url | Whether contact information or a URL appears |
| source | synthetic or public dataset reference |
| template_group | Identifier for related example templates |

## 8. Quality control

Before accepting an example:
- Verify that its label matches its meaning.
- Check language naturalness.
- Remove personal information.
- Check for duplicates and near-duplicates.
- Verify the writing format.
- Make sure similar examples are annotated consistently.

Arabic and Arabizi examples should be checked by
a Tunisian Arabic speaker whenever possible.

## 9. Limitations

Synthetic examples may not represent the full diversity
of real ByMap posts.

A small dataset cannot establish production-level
moderation performance.

All evaluation results must be interpreted with
these limitations in mind.
