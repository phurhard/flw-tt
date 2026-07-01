import re

def clean_log_message(text=""):
    text = re.sub(r"\b[a-z]+_\d+\b", "<ID>", text)
    text = re.sub(r"\b\d+(?=\s?(mb|gb|kb|ms|s|rps|rpm|%)\b)", "<NUM>", text, flags=re.I)
    text = re.sub(r"(?<=retried )\d+(?= times)", "<NUM>", text, flags=re.I)
    text = re.sub(r"\b\d+/\d+\b", "<NUM>", text)
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}t[\d:]+z\b", "<TIME>", text)
    text = re.sub(r"\b\d{4,}\b", "<NUM>", text)
    return text


def preprocess(logs_df, source_col="log_message", target_col="cleaned_data"):
    """Clean log messages and drop cleaned-message duplicates. Returns a new DataFrame."""
    df = logs_df.copy()
    df[target_col] = df[source_col].map(clean_log_message)
    df = df.drop_duplicates(subset=[target_col]).reset_index(drop=True)
    return df
