"""NLP utilities: preprocessing, dual sentiment, TF-IDF, similarity."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Paths & lexicons (aligned with Text_Mining_Project_final.ipynb)
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "product_reviews_500.csv"

STOPWORDS = {
    "the", "and", "is", "in", "it", "of", "to", "a", "an", "this", "are", "for",
    "with", "on", "at", "by", "that", "was", "as", "be", "or", "has", "its",
    "very", "have", "i", "my", "me", "we", "you", "your", "they", "their", "our",
    "these", "all", "not", "more", "also", "but", "so", "than", "when", "which",
    "too", "some", "get", "do", "does", "did", "been", "from", "during", "about",
    "after", "over", "up", "out", "no", "into", "just", "how", "any",
    "can", "there", "what", "who", "him", "her", "she", "he", "his", "every",
    "even", "still", "only", "would", "much", "without",
}

POSITIVE_WORDS = {
    "amazing", "excellent", "great", "good", "outstanding", "fantastic", "wonderful",
    "beautiful", "brilliant", "superb", "impressive", "comfortable", "clear", "smooth",
    "accurate", "useful", "convenient", "enjoyable", "recommend", "stylish", "vibrant",
    "satisfying", "solid", "premium", "stunning", "sharp", "vivid", "efficient",
    "fast", "portable", "compact", "durable", "easy", "light", "reliable", "perfect",
    "exceptional", "clean", "intuitive", "natural", "rich", "crisp", "deep", "bright",
    "responsive", "stable", "polished", "seamless", "robust", "loud", "glad", "love",
    "loved", "helpful", "impressed", "best", "better", "worth", "happy", "pleased",
}

NEGATIVE_WORDS = {
    "poor", "bad", "terrible", "awful", "horrible", "disappointing", "cheap", "slow",
    "frustrating", "buggy", "fragile", "noisy", "short", "weak", "stiff", "inconsistent",
    "inaccurate", "confusing", "unstable", "flimsy", "mediocre", "overpriced", "crashes",
    "hot", "heavy", "tangled", "unresponsive", "washed", "dull", "ghosting", "bleed",
    "wobbles", "uncomfortable", "broken", "defective", "useless", "annoying",
    "unreliable", "distorts", "fails", "defect", "inadequate", "scratches",
    "disappointed", "waste", "difficult", "broke", "embarrassingly", "unwanted",
}


def preprocess(text: str) -> list[str]:
    """Lowercase, strip punctuation, tokenize, remove stopwords."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    return [t for t in tokens if t not in STOPWORDS and len(t) > 2]


def tokens_to_text(tokens: list[str]) -> str:
    return " ".join(tokens)


def term_frequency(tokens: list[str]) -> dict[str, float]:
    total = len(tokens)
    if total == 0:
        return {}
    counts = Counter(tokens)
    return {term: round(count / total, 4) for term, count in counts.items()}


def compute_tfidf_manual(tokens: list[str], df_scores: dict[str, int], n_docs: int) -> dict[str, float]:
    """Notebook-style TF-IDF for a single document."""
    tf = term_frequency(tokens)
    tfidf = {}
    for term, tf_val in tf.items():
        idf = math.log(n_docs / df_scores.get(term, 1))
        tfidf[term] = round(tf_val * idf, 4)
    return tfidf


def classify_word(token: str) -> str:
    if token in POSITIVE_WORDS:
        return "positive"
    if token in NEGATIVE_WORDS:
        return "negative"
    return "neutral"


def highlight_tokens(tokens: list[str]) -> dict[str, list[str]]:
    pos, neg, neu = [], [], []
    for t in tokens:
        cat = classify_word(t)
        if cat == "positive":
            pos.append(t)
        elif cat == "negative":
            neg.append(t)
        else:
            neu.append(t)
    return {"positive": pos, "negative": neg, "neutral": neu}


def lexicon_sentiment(tokens: list[str]) -> dict:
    pos_hits = [t for t in tokens if t in POSITIVE_WORDS]
    neg_hits = [t for t in tokens if t in NEGATIVE_WORDS]
    score = len(pos_hits) - len(neg_hits)
    if score > 0:
        label = "Positive"
    elif score < 0:
        label = "Negative"
    else:
        label = "Neutral"
    return {
        "label": label,
        "score": score,
        "pos_count": len(pos_hits),
        "neg_count": len(neg_hits),
        "pos_words": pos_hits,
        "neg_words": neg_hits,
        "compound": None,
    }


def vader_sentiment(text: str, analyzer) -> dict:
    scores = analyzer.polarity_scores(text)
    compound = scores["compound"]
    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"
    return {
        "label": label,
        "score": compound,
        "pos_count": None,
        "neg_count": None,
        "pos_words": [],
        "neg_words": [],
        "compound": compound,
        "scores": scores,
    }


def engines_agree(vader_label: str, lexicon_label: str) -> bool:
    return vader_label == lexicon_label


def build_explanation(tokens: list[str], label: str) -> dict[str, str]:
    highlighted = highlight_tokens(tokens)
    pos_str = ", ".join(f'"{w}"' for w in highlighted["positive"][:12]) or "none detected"
    neg_str = ", ".join(f'"{w}"' for w in highlighted["negative"][:12]) or "none detected"

    if label == "Positive":
        reason = f"Positive because words like: {pos_str}"
        if highlighted["negative"]:
            reason += f". Despite negative cues: {neg_str}"
    elif label == "Negative":
        reason = f"Negative because words like: {neg_str}"
        if highlighted["positive"]:
            reason += f". Despite positive cues: {pos_str}"
    else:
        reason = (
            f"Neutral — balanced or weak signals. "
            f"Positive cues: {pos_str}. Negative cues: {neg_str}."
        )
    return {
        "summary": reason,
        "positive_words": highlighted["positive"],
        "negative_words": highlighted["negative"],
        "neutral_words": highlighted["neutral"],
    }


def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def build_sklearn_tfidf(corpus_texts: list[str]) -> tuple[TfidfVectorizer, np.ndarray]:
    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
    )
    matrix = vectorizer.fit_transform(corpus_texts)
    return vectorizer, matrix


def top_tfidf_keywords(
    text: str, vectorizer: TfidfVectorizer, top_n: int = 10
) -> pd.DataFrame:
    vec = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()
    scores = vec.toarray().flatten()
    indices = np.argsort(scores)[::-1][:top_n]
    rows = []
    for idx in indices:
        if scores[idx] > 0:
            rows.append({"keyword": feature_names[idx], "tfidf_score": round(float(scores[idx]), 4)})
    return pd.DataFrame(rows)


def find_similar_reviews(
    text: str,
    vectorizer: TfidfVectorizer,
    matrix: np.ndarray,
    df: pd.DataFrame,
    top_k: int = 3,
) -> pd.DataFrame:
    query_vec = vectorizer.transform([text])
    sims = cosine_similarity(query_vec, matrix).flatten()
    top_idx = np.argsort(sims)[::-1][:top_k]
    results = []
    for rank, idx in enumerate(top_idx, start=1):
        row = df.iloc[idx]
        results.append(
            {
                "rank": rank,
                "doc_id": row["doc_id"],
                "product": row["product"],
                "similarity": round(float(sims[idx]), 4),
                "review_text": row["review_text"],
                "sentiment_label": row["sentiment_label"],
                "rating": row["rating"],
            }
        )
    return pd.DataFrame(results)


def corpus_word_frequency(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    counter: Counter = Counter()
    for text in df["review_text"]:
        counter.update(preprocess(text))
    items = counter.most_common(top_n)
    return pd.DataFrame(items, columns=["word", "count"])


def avg_review_length(df: pd.DataFrame) -> float:
    return df["review_text"].str.split().str.len().mean()


def category_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["product", "sentiment_label"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
