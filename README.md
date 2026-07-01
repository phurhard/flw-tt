# Flutterwave AI Engineer Technical Assessment

## Log Root-Cause Classification Pipeline

A lightweight AI pipeline that classifies system log entries into 8 predefined
root-cause categories, generates a structured summary per entry, and reports
classification metrics.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Dataset:** not included in this repo. Place the provided dataset at
`data/raw/flw.xlsx` before running the pipeline.

**API key:** the summary step calls Gemini. Copy `.env.example` to `.env` and
set `GEMINI_API_KEY=your-key`. The `.env` file is gitignored. Classification and
evaluation run without a key; only summary generation needs it.

## Usage

```Shell
# Train: runs stratified cross-validation, saves the model, metrics.json,
# and confusion_matrix.png
python -m src.train

# Classify a single log (returns label, confidence, needs_review)
python -m src.inference

# Generate a structured summary for a log (classify -> ground -> summarize)
python -m src.summarize
```

A full pipeline call from the outside is two decoupled steps:

```python
from src.data_loader import load_data
from src.inference import predict
from src.summarize import summarize

_, labels_df = load_data()
pred = predict(log)                                  # classifier
summary = summarize(log, pred["label"], labels_df)   # summarizer
```

## Model approach and reasoning

Logistic Regression was chosen for its native probability outputs (needed for
confidence-based routing) and strong performance on sparse high-dimensional
text. Linear SVM was the main alternative but lacks out-of-the-box
probabilities; tree ensembles suit tabular rather than sparse-text data; and
fine-tuned transformers were rejected as too data-hungry for a 74-row
lightweight prototype.

Features are TF-IDF (Term Frequency - Inverse Document Frequency) (1-2 grams) over the cleaned log text, chosen over sentence
embeddings to keep the setup light and appropriate for the small dataset.
Embeddings are the natural next step: they would capture semantic similarity
that TF-IDF misses (for example, the overlap between the two auth-related
categories), but only become justified with more data.

### Confidence thresholding

Because the classifier is closed-set over 8 labels, it cannot abstain, every log
receives one of the 8 labels regardless of certainty. To avoid trusting weak
predictions, predictions below a confidence threshold are routed to
`needs_review` for human inspection.

The threshold was initially set to 0.5, but observation showed that even correct
predictions scored only ~0.30 to 0.42, a consequence of `class_weight="balanced"`
flattening probability peaks and probability mass splitting across 8 classes,
not of poor predictions.

Testing real logs against out-of-distribution inputs revealed a clean separation
(real => 0.30 to 0.42, nonsense => 0.14 to 0.17), so the threshold was
recalibrated to 0.25, sitting in the gap. The margin is narrow and the
calibration sample small, so routing is directional rather than precise. More
data would yield better-separated confidences.

## Data preprocessing

The cleaner normalizes noise (IDs, numbers-with-units, ratios, timestamps,
4+ digit bare numbers) while preserving status codes and bracketed components
verified against real messages. Only bare numbers of 4 digits or more are
collapsed, so short numbers survive, and this deliberately keeps HTTP status
codes intact because the crosstab showed they map near-deterministically to
labels (401 to RC-01, 429 to RC-04, 502 to RC-03, with 500 being the ambiguous
exception). Dedup on cleaned text is justified because the collapses are
noise-only and no cleaned message maps to conflicting labels, which I verified
with a conflict check before deduping. The result is 74 unique log patterns with
classes still reasonably balanced, the smallest being RC-06 at 5.

The `service` column was excluded from the features. It names the emitting
service, which disagreed with the actual failing component (the bracketed
`[component]` in the message) in 108 of 120 rows, so it carries no root-cause
signal and would risk a spurious correlation on such a small dataset. `log_id`
and `timestamp` were dropped as identifiers, and `severity` as a weak and
partly redundant signal already implied by the message text.

After dedup the smallest class (RC-06) has 5 examples, so k=3 stratified
cross-validation is used rather than k=5, to avoid per-fold test sets collapsing
to a single example.

## Evaluation results

Evaluated via stratified 3-fold cross-validation (k=3 for the reason above).
`metrics.json` and `confusion_matrix.png` are in `outputs/`.

Initial result (before class weighting):

```
              precision    recall  f1-score   support

       RC-01       0.56      0.82      0.67        11
       RC-02       0.00      0.00      0.00         6
       RC-03       0.75      0.92      0.83        13
       RC-04       1.00      0.38      0.55         8
       RC-05       0.71      1.00      0.83        12
       RC-06       0.00      0.00      0.00         5
       RC-07       1.00      0.50      0.67         8
       RC-08       0.56      0.91      0.69        11

    accuracy                           0.68        74
   macro avg       0.57      0.57      0.53        74
weighted avg       0.63      0.68      0.61        74
```

I then set `class_weight="balanced"` on the LogisticRegression model. This
rescued RC-02, which the unweighted model had ignored entirely (0.00 F1), by
forcing the model to attend to the minority classes. RC-06 remained at 0.00
because 5 examples is too few to learn from, weighting alone cannot manufacture
signal that the data does not contain.

```
Accuracy: 0.73

Classification Report:
              precision    recall  f1-score   support

       RC-01       0.53      0.73      0.62        11
       RC-02       0.56      0.83      0.67         6
       RC-03       0.91      0.77      0.83        13
       RC-04       0.80      0.50      0.62         8
       RC-05       0.80      1.00      0.89        12
       RC-06       0.00      0.00      0.00         5
       RC-07       0.88      0.88      0.88         8
       RC-08       0.80      0.73      0.76        11

    accuracy                           0.73        74
   macro avg       0.66      0.68      0.66        74
weighted avg       0.71      0.73      0.71        74
```

Balancing raised accuracy from 0.68 to 0.73 and macro-F1 from 0.53 to 0.66,
primarily by rescuing RC-02 (0.00 to 0.67). Both accuracy and macro-F1 rose
together, so the gain was not a trade of one against the other. RC-06 stayed at
0.00: with only 5 rows it is too under-sampled for this dataset, and a larger
sample for these minority labels would be needed to learn them.

Reading the confusion matrix.

The confusion matrix reveals RC-06 (Insufficient Permissions) is systematically
misclassified as RC-01 (Authentication Failure), 4 of 5 cases, reflecting
genuine semantic overlap between the two auth-related categories that the model
cannot disambiguate given only 5 RC-06 training examples. RC-01 also acts as an
over-predicted 'default' class, lowering its precision to 0.53.

## Tradeoffs

Each decision below is framed as what was chosen, what it costs, and why it is
justified.

- **`class_weight="balanced"`.** Chose it, which costs flatter confidence scores
  (peaks pulled down, see thresholding), justified because it rescued RC-02 from
  0.00 F1 and lifted macro-F1 from 0.53 to 0.66 with accuracy rising too.
- **Dedup on cleaned text.** Chose it, which costs training rows (120 down to
  74), justified because cleaned-identical near-duplicates would leak between
  train and test folds and inflate metrics; the smaller number is the honest
  one.
- **Confidence threshold at 0.25.** Chose it over the default 0.5, which costs
  precision in routing (narrow margin, small calibration sample), justified
  because real logs scored 0.30 to 0.42 and out-of-distribution inputs 0.14 to
  0.17, leaving a clean gap the threshold sits in.
- **TF-IDF over embeddings.** Selected over the semantic similarity
  embeddings would capture, justified by the need for a lightweight
  prototype on little data.

## Summary generation

Each log plus its predicted label produces a structured JSON summary with the
fields `issue`, `probable_root_cause`, `affected_component`, `severity`, and
`suggested_action`, generated by an LLM (Gemini `gemini-2.5-flash`).

The key design point is that the summary is **grounded**: the probable root
cause comes from the classifier's predicted label and the suggested action from
the labels sheet's `typical_resolution`, both handed to the LLM in the prompt.
The model phrases them rather than inventing them, which makes the output
hallucination-resistant, it describes the root cause the pipeline already
determined instead of guessing a new one.

The summarizer receives the **raw** log text (unlike the classifier, which gets
cleaned text) because a human reading the summary wants the real detail, the
actual status code, service name, and identifiers, not the normalized
placeholders. Two consumers, two different inputs.

The LLM call is isolated behind a single `call_llm(prompt)` function (prompt in,
text out), so the backend is swappable, a local Ollama model could replace
Gemini without changing anything else in the pipeline.

## Limitations

- The primary limitation is data volume (74 rows after dedup), with the smallest
  class (RC-06) at 5 examples. This is a data-scarcity issue, not a model flaw,
  more labeled data, particularly for under-represented classes, would reduce
  imbalance, likely remove the need for `class_weight="balanced"` (sharpening
  confidences and widening the routing gap), and resolve the systematic
  RC-06 => RC-01 confusion.
- The confidence margin is narrow and the calibration sample small, so
  threshold-based routing is directional rather than precise.
- Some 3-digit non-status numbers survive normalization. This is an accepted
  tradeoff to protect HTTP status codes, which carry strong label signal.
- Summary quality is hard to measure objectively and was evaluated only
  qualitatively here.
- The classifier is closed-set over 8 categories based on the sample file. A
  novel root cause would be forced into the nearest existing label, mitigated
  only by the confidence flag.
- Noise categories were identified by manual inspection, which suits a 120-row
  dataset. At scale this would be replaced by frequency-based analysis and
  automated log-template mining (e.g. Drain) to detect variable fields without
  manual review.

## Productionizing this system

**Monitoring.** Track the prediction distribution (are certain labels suddenly
dominating?), per-class confidence, and the rate of `needs_review` flags. Where
ground truth eventually arrives (human corrections, resolved tickets), track
live accuracy against it.

**Drift detection.** Distinguish data drift (incoming log text changes, new
services or message formats) from concept drift (the same log now maps to a
different root cause). Both surface as a rising rate of low-confidence or
human-corrected predictions, which is the signal to trigger retraining once it
breaches a threshold.

**Scaling.** Inference is stateless and embarrassingly parallel, so scale
horizontally behind a queue and batch where possible. The classifier is cheap;
the LLM summary is the rate-limited and costlier step, so it can be batched,
cached, or reserved for high-severity or low-confidence logs.

**Reliability.** Keep the confidence threshold with a human-in-the-loop fallback.
Degrade gracefully if the LLM summary service is down, still return the
classification and mark the summary unavailable rather than failing the whole
request (the parser already returns a fallback dict instead of crashing).
Version the models and keep a rollback path.

**Data growth path.** As labeled data grows, the imbalance shrinks and
`class_weight="balanced"` can likely be dropped, sharpening confidences and
resolving RC-06. At sufficient scale a fine-tuned transformer or embedding-based
classifier becomes justified over TF-IDF.

## Repository structure

```
src/
  data_loader.py     # load xlsx sheets, label order
  preprocessing.py   # clean_log_message + dedup
  features.py        # TF-IDF vectorizer
  train.py           # CV, fit, save model + metrics + confusion matrix
  inference.py       # predict(): label, confidence, needs_review
  summarize.py       # lookup_label -> build_prompt -> call_llm -> parse_response
data/raw/            # place flw.xlsx here
models/              # model.joblib
outputs/             # metrics.json, confusion_matrix.png
notebooks/           # eda.ipynb
```

## Demo

_[Video link](https://drive.google.com/file/d/1ZTr_3BOlvlGA2A452ISnguxRlz6Uy6M-/view?usp=drive_link)._