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

## Data preprocessing
The cleaner normalizes noise (IDs, numbers-with-units, ratios, timestamps, 4+ digit bare numbers) while preserving status codes and bracketed components verified against real messages. Dedup on cleaned text is justified because the collapses are noise-only and no cleaned message maps to conflicting labels (i ran the conflict check). Result is 74 unique log patterns, classes still reasonably balanced, smallest class RC-06 at 5. And i've noted the two things that flow downstream the "3-digit non-status numbers occasionally survive" limitation.
After dedup the smallest class (RC-06) has 5 examples, so k=3 stratified cross-validation is used rather than k=5, to avoid per-fold test sets collapsing to a single example
feature creation is done using TF-IDF instead of embeddings cause of the need to keep this setup light and ensure it still fits out little data.
## Evaluation results


## Tradeoffs
- For th feature creation, had to leave out the use of embeddings so we don't have a heavy setup.

## Limitations

- Assumes only 8 root root-cause categories exists based on teh sample file.
- Noise categories were identified by manual inspection, which suits a 120-row dataset. At scale this would be replaced by frequency-based analysis and automated log-template mining (e.g. Drain) to detect variable fields without manual review.
## Productionizing this system


## Demo
