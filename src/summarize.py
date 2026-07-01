import json
import os

from dotenv import load_dotenv
from google import genai

load_dotenv()

MODEL = "gemini-2.5-flash"
key = os.environ.get("GEMINI_API_KEY")

client = genai.Client(api_key=key)


def lookup_label(labels_df, predicted_label):
    row = labels_df[labels_df["id"] == predicted_label]
    if row.empty:
        raise KeyError(f"label id {predicted_label!r} not found in labels sheet")
    row = row.iloc[0]
    return {
        "label": row["label"],
        "description": row["description"],
        "typical_resolution": row["typical_resolution"],
    }


def build_prompt(log_text, label_info):
    """Assemble the LLM instruction."""
    return f"""You are summarizing a system log. Here is the log: {log_text}
Our classifier identified the root cause as {label_info['label']}: {label_info['description']}
The typical resolution is: {label_info['typical_resolution']}
Produce a JSON object with these exact fields: issue, probable_root_cause, affected_component, severity, suggested_action. Base probable_root_cause and suggested_action on the information provided. Return only valid JSON, no other text."""


def call_llm(prompt):
    """Prompt in, text out."""
    try:
        return client.models.generate_content(model=MODEL, contents=prompt).text
    except Exception as e:
        return f"[LLM_ERROR] {e}"


def parse_response(text):
    """LLM text -> dict. Strips ```json fences, parses JSON. Any failure
    (malformed JSON, junk, or an [LLM_ERROR] marker — none of which are JSON)
    falls through to a fallback dict so one bad response can't kill a batch."""
    cleaned = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        return {"error": "could not parse summary", "raw": text}


def summarize(log_text, predicted_label, labels_df):
    """Public entry point."""
    info = lookup_label(labels_df, predicted_label)
    prompt = build_prompt(log_text, info)
    return parse_response(call_llm(prompt))


if __name__ == "__main__":
    from src.data_loader import load_data

    logs_df, labels_df = load_data()

    for lbl in logs_df["root_cause_label"].unique():
        assert lookup_label(labels_df, lbl)["label"], lbl

    rc03 = logs_df[logs_df["root_cause_label"] == "RC-03"].iloc[0]
    summary = summarize(rc03["log_message"], "RC-03", labels_df)
    print(json.dumps(summary, indent=2))

