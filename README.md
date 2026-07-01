# FLutterwave AI Engineer Technical Assesment.

# Log Root-Cause Classification Pipeline

A lightweight AI pipeline that classifies system log entries into predefined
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

## Usage

## Model approach and reasoning
Logistic Regression was chosen for its native probability outputs (needed for confidence-based routing) and strong performance on sparse high-dimensional text. Linear SVM was the main alternative but lacks out-of-the-box probabilities; tree ensembles suit tabular rather than sparse-text data; and fine-tuned transformers were rejected as too data-hungry for a 74-row lightweight prototype.

## Data preprocessing
The cleaner normalizes noise (IDs, numbers-with-units, ratios, timestamps, 4+ digit bare numbers) while preserving status codes and bracketed components verified against real messages. Dedup on cleaned text is justified because the collapses are noise-only and no cleaned message maps to conflicting labels (i ran the conflict check). Result is 74 unique log patterns, classes still reasonably balanced, smallest class RC-06 at 5. And i've noted the two things that flow downstream the "3-digit non-status numbers occasionally survive" limitation.
After dedup the smallest class (RC-06) has 5 examples, so k=3 stratified cross-validation is used rather than k=5, to avoid per-fold test sets collapsing to a single example
feature creation is done using TF-IDF instead of embeddings cause of the need to keep this setup light and ensure it still fits out little data.
## Evaluation results
First Accuracy: 0.68
First Classification Report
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

Then i had to fine tune by setting the class_weight=balanced on the logisticregression model.
this greatly improved the metrics, as it made the models to take into consideation the RC-02 and RC-06 it was not taking into consideration before.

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
Accuracy: 0.68 => 0.73 (up)
Macro-F1: 0.53 => 0.66 (up a lot this is the headline)
RC-02: 0.00 => 0.67 (rescued completely, was always wrong, now solid)
So class_weight="balanced" did exactly what it should, it pulled RC-02 off zero, and notably both accuracy and macro-F1 went up together.

The new values shows that the RC-02 are being calculated now, however RC-06 is still not used, this is due to the fact that it has just 5 rows and for this dataset it's imensely small. So a larger dataset would give a better response for these root labels.

Reading the confusion matrix.
The confusion matrix reveals RC-06 (Insufficient Permissions) is systematically misclassified as RC-01 (Authentication Failure) 4 of 5 cases reflecting genuine semantic overlap between the two auth-related categories that the model cannot disambiguate given only 5 RC-06 training examples. RC-01 also acts as an over-predicted 'default' class, lowering its precision to 0.53.

## Tradeoffs
- For the feature creation, had to leave out the use of embeddings so we don't have a heavy setup.
- Had to allow the RC-06 to be ignored since the data row are small.

## Limitations

- Assumes only 8 root root-cause categories exists based on the sample file.
- Noise categories were identified by manual inspection, which suits a 120-row dataset. At scale this would be replaced by frequency-based analysis and automated log-template mining (e.g. Drain) to detect variable fields without manual review.
- Low data row for RC-06, hence the model misclassification of it
## Productionizing this system


## Demo
