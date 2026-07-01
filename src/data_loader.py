import pandas as pd
import config

def load_data(input_file=config.INPUT_FILE):
    sheets = pd.read_excel(input_file, sheet_name=None)
    logs_df = sheets.get("log_dataset")
    labels_df = sheets.get("root_cause_labels")
    if logs_df is None or labels_df is None:
        raise ValueError(
            f"Expected sheets 'log_dataset' and 'root_cause_labels'; "
            f"found {list(sheets.keys())}"
        )
    return logs_df, labels_df

def get_label_order(labels_df):
    """Return the RC IDs in deterministic sorted order (single source of truth for label order)."""
    return sorted(labels_df["id"].tolist())
