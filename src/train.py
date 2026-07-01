from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_predict, StratifiedKFold
import joblib
import json

import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
import config
from src.preprocessing import preprocess
from src.data_loader import load_data, get_label_order
from src.features import build_tfidf

def main():
    # LOAD DATA 
    logs_df, labels_df = load_data()
    df = preprocess(logs_df)
    X = df["cleaned_data"]
    y = df["root_cause_label"]

    model = LogisticRegression(max_iter=1000, random_state=config.SEED, class_weight="balanced")
    pipe = Pipeline([
        ("tfidf", build_tfidf()),
        ("clf", model),
    ])
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)

    y_pred = cross_val_predict(pipe, X, y, cv=cv)
    pipe.fit(X, y)
    joblib.dump(pipe, config.MODEL_PATH)

    print(f"Model saved to {config.MODEL_PATH}")

    labels = get_label_order(labels_df)
    
    ConfusionMatrixDisplay.from_predictions(y, y_pred, labels=labels)
    
    plt.savefig(config.CONFUSION_MATRIX_PATH, bbox_inches="tight")
    plt.close()
    
    # Calculate accuracy
    acc = accuracy_score(y, y_pred)
    print(f"Accuracy: {acc:.2f}")

    # Generate a detailed classification report
    print("\nClassification Report:")
    print(classification_report(y, y_pred, zero_division=0))
    res = classification_report(y, y_pred, output_dict=True, zero_division=0)
    with open(config.METRICS_PATH, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
