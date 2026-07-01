from sklearn.feature_extraction.text import TfidfVectorizer

def build_tfidf():
    """Return an unfitted TF-IDF vectorizer."""
    return TfidfVectorizer(ngram_range=(1, 2), min_df=1)
