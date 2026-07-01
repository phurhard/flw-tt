import joblib
import config
from src.preprocessing import clean_log_message


data = joblib.load(config.MODEL_PATH)


def predict(text):
    text = clean_log_message(text)
    conf = data.predict_proba([text])[0].max()
    res = data.predict([text])[0]
    needs_review = bool(conf < config.CONF_THRESHOLD)
    return {
        "label": res,
        "needs_review": needs_review,
        "confidence": float(conf)
    }
    

if __name__ == "__main__":
    print(predict("So what's for today. You going to the office or remote ?"))
    print(predict("WARN [data-enrichment] Third-party enrichment API Flutterwave slow response: 5159ms (SLA: 2000ms)."))
