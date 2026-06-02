"""
AI Text Mining & Sentiment Intelligence Dashboard
Streamlit application for sentiment analysis, TF-IDF, and cosine similarity.
"""

from __future__ import annotations

import nltk
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from nltk.sentiment import SentimentIntensityAnalyzer

from nlp_processing import (
    avg_review_length,
    build_explanation,
    build_sklearn_tfidf,
    category_sentiment,
    corpus_word_frequency,
    engines_agree,
    find_similar_reviews,
    highlight_tokens,
    lexicon_sentiment,
    load_dataset,
    preprocess,
    top_tfidf_keywords,
    vader_sentiment,
)

# ---------------------------------------------------------------------------
# Page config & styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI Text Mining & Sentiment Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header { font-size: 2rem; font-weight: 700; margin-bottom: 0.25rem; }
    .sub-header { color: #6b7280; margin-bottom: 1.5rem; }
    .sent-positive { background: #d1fae5; color: #065f46; padding: 0.5rem 1rem;
                     border-radius: 8px; font-weight: 600; }
    .sent-negative { background: #fee2e2; color: #991b1b; padding: 0.5rem 1rem;
                     border-radius: 8px; font-weight: 600; }
    .sent-neutral { background: #fef3c7; color: #92400e; padding: 0.5rem 1rem;
                    border-radius: 8px; font-weight: 600; }
    .agree-box { background: #ecfdf5; border-left: 4px solid #10b981; padding: 1rem;
                 border-radius: 6px; margin: 0.5rem 0; }
    .disagree-box { background: #fff7ed; border-left: 4px solid #f59e0b; padding: 1rem;
                     border-radius: 6px; margin: 0.5rem 0; }
    .word-pos { color: #059669; font-weight: 600; }
    .word-neg { color: #dc2626; font-weight: 600; }
    .word-neu { color: #6b7280; }
    </style>
    """,
    unsafe_allow_html=True,
)

SENTIMENT_COLORS = {"Positive": "#10b981", "Negative": "#ef4444", "Neutral": "#f59e0b"}


@st.cache_resource
def get_vader() -> SentimentIntensityAnalyzer:
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
    return SentimentIntensityAnalyzer()


@st.cache_data
def load_data_and_tfidf():
    df = load_dataset()
    corpus = df["review_text"].astype(str).tolist()
    vectorizer, matrix = build_sklearn_tfidf(corpus)
    return df, vectorizer, matrix


def sentiment_badge(label: str) -> str:
    css = {
        "Positive": "sent-positive",
        "Negative": "sent-negative",
        "Neutral": "sent-neutral",
    }.get(label, "sent-neutral")
    emoji = {"Positive": "👍", "Negative": "👎", "Neutral": "⭐"}.get(label, "")
    return f'<span class="{css}">{emoji} {label}</span>'


def plot_sentiment_comparison(vader_res: dict, lex_res: dict) -> go.Figure:
    labels = ["VADER (compound)", "Lexicon (score)"]
    vader_val = vader_res.get("compound") or 0
    lex_val = lex_res.get("score") or 0
    colors = [
        SENTIMENT_COLORS.get(vader_res["label"], "#94a3b8"),
        SENTIMENT_COLORS.get(lex_res["label"], "#94a3b8"),
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=[vader_val, lex_val],
                marker_color=colors,
                text=[vader_res["label"], lex_res["label"]],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="Dual Sentiment Engine Scores",
        yaxis_title="Score",
        height=380,
        template="plotly_white",
    )
    return fig


def similarity_gauge(score: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score * 100,
            number={"suffix": "%", "font": {"size": 28}},
            title={"text": "Cosine Similarity"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#3b82f6"},
                "steps": [
                    {"range": [0, 40], "color": "#fee2e2"},
                    {"range": [40, 70], "color": "#fef3c7"},
                    {"range": [70, 100], "color": "#d1fae5"},
                ],
            },
        )
    )
    fig.update_layout(height=280, margin=dict(t=40, b=20, l=30, r=30))
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("🧠 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["📝 Analyze Review", "📊 Dataset Insights", "🔍 Similar Reviews"],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Stack:** Streamlit · pandas · sklearn · NLTK VADER · Plotly"
)
st.sidebar.markdown("**Dataset:** 500 product reviews")

df, tfidf_vectorizer, tfidf_matrix = load_data_and_tfidf()
vader = get_vader()

# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

if page == "📝 Analyze Review":
    st.markdown('<p class="main-header">🧠 AI Text Mining & Sentiment Intelligence Dashboard</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Smart Review Analyzer — dual sentiment, TF-IDF keywords, explainable AI</p>',
        unsafe_allow_html=True,
    )

    default_text = (
        "Outstanding audio performance for the price. Very impressed with the quality "
        "and build. Highly recommend this product."
    )
    review = st.text_area(
        "Enter a product review",
        value=default_text,
        height=140,
        placeholder="Type or paste your review here...",
    )

    analyze = st.button("🔬 Analyze Review", type="primary", use_container_width=False)

    if analyze and review.strip():
        tokens = preprocess(review)
        vader_res = vader_sentiment(review, vader)
        lex_res = lexicon_sentiment(tokens)
        agree = engines_agree(vader_res["label"], lex_res["label"])
        explain = build_explanation(tokens, lex_res["label"])

        st.markdown("### 🧹 Preprocessed tokens")
        st.code(", ".join(tokens) if tokens else "(empty)")

        st.markdown("### 🧠 Dual Sentiment Engine")
        col1, col2, col3 = st.columns([1, 1, 1])

        with col1:
            st.markdown("#### Method 1: VADER (NLTK)")
            st.markdown(sentiment_badge(vader_res["label"]), unsafe_allow_html=True)
            st.metric("Compound polarity", f"{vader_res['compound']:.3f}")
            if vader_res.get("scores"):
                s = vader_res["scores"]
                st.caption(
                    f"pos: {s['pos']:.2f} · neu: {s['neu']:.2f} · neg: {s['neg']:.2f}"
                )

        with col2:
            st.markdown("#### Method 2: Lexicon scoring")
            st.markdown(sentiment_badge(lex_res["label"]), unsafe_allow_html=True)
            st.metric("Lexicon score", lex_res["score"])
            st.caption(
                f"👍 hits: {lex_res['pos_count']} · 👎 hits: {lex_res['neg_count']}"
            )

        with col3:
            st.markdown("#### Agreement")
            if agree:
                st.markdown(
                    '<div class="agree-box">✅ <b>Agreement</b><br>Both engines predict '
                    f'<b>{vader_res["label"]}</b>.</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="disagree-box">⚠️ <b>Disagreement</b><br>'
                    f'VADER: <b>{vader_res["label"]}</b> vs Lexicon: <b>{lex_res["label"]}</b>.</div>',
                    unsafe_allow_html=True,
                )

        st.plotly_chart(
            plot_sentiment_comparison(vader_res, lex_res),
            use_container_width=True,
        )

        st.markdown("### 📝 Word-level highlights")
        hl = highlight_tokens(tokens)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.success("👍 Positive: " + (", ".join(hl["positive"]) or "—"))
        with c2:
            st.error("👎 Negative: " + (", ".join(hl["negative"]) or "—"))
        with c3:
            st.warning("⭐ Neutral: " + (", ".join(hl["neutral"][:15]) or "—"))

        st.markdown("### 🧾 Explainable AI — Why this sentiment?")
        st.info(explain["summary"])

        st.markdown("### 🔍 TF-IDF Keyword Intelligence")
        kw_df = top_tfidf_keywords(review, tfidf_vectorizer, top_n=10)
        if kw_df.empty:
            st.warning("No distinctive TF-IDF keywords found for this text.")
        else:
            col_a, col_b = st.columns([1, 1])
            with col_a:
                st.dataframe(kw_df, use_container_width=True, hide_index=True)
            with col_b:
                fig_kw = px.bar(
                    kw_df,
                    x="tfidf_score",
                    y="keyword",
                    orientation="h",
                    title="Top 10 TF-IDF Keywords",
                    color="tfidf_score",
                    color_continuous_scale="Blues",
                )
                fig_kw.update_layout(yaxis={"categoryorder": "total ascending"}, height=400)
                st.plotly_chart(fig_kw, use_container_width=True)

        st.markdown("### 🔗 Quick similarity (top match)")
        sim_df = find_similar_reviews(review, tfidf_vectorizer, tfidf_matrix, df, top_k=1)
        if not sim_df.empty:
            best = sim_df.iloc[0]
            st.plotly_chart(similarity_gauge(best["similarity"]), use_container_width=True)
            st.caption(
                f"Most similar: **{best['doc_id']}** ({best['product']}) — "
                f"label: {best['sentiment_label']}, rating: {best['rating']}"
            )
            with st.expander("View similar review text"):
                st.write(best["review_text"])

    elif analyze:
        st.warning("Please enter a review to analyze.")

elif page == "📊 Dataset Insights":
    st.markdown('<p class="main-header">📊 Dataset Analytics Dashboard</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Corpus-level sentiment, vocabulary, and category breakdown</p>',
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total reviews", len(df))
    m2.metric("Products", df["product"].nunique())
    m3.metric("Avg review length (words)", f"{avg_review_length(df):.1f}")
    m4.metric(
        "Positive / Negative",
        f"{(df['sentiment_label'] == 'Positive').sum()} / "
        f"{(df['sentiment_label'] == 'Negative').sum()}",
    )

    col1, col2 = st.columns(2)

    with col1:
        sent_counts = df["sentiment_label"].value_counts().reset_index()
        sent_counts.columns = ["sentiment", "count"]
        fig_pie = px.pie(
            sent_counts,
            values="count",
            names="sentiment",
            title="Sentiment Distribution",
            color="sentiment",
            color_discrete_map=SENTIMENT_COLORS,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        fig_bar = px.bar(
            sent_counts,
            x="sentiment",
            y="count",
            title="Sentiment Counts",
            color="sentiment",
            color_discrete_map=SENTIMENT_COLORS,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("### 📦 Category-wise sentiment")
    cat_df = category_sentiment(df)
    if "Positive" not in cat_df.columns:
        cat_df["Positive"] = 0
    if "Negative" not in cat_df.columns:
        cat_df["Negative"] = 0
    fig_cat = px.bar(
        cat_df,
        x="product",
        y=["Positive", "Negative"],
        title="Sentiment by Product Category",
        barmode="group",
        color_discrete_map={"Positive": "#10b981", "Negative": "#ef4444"},
    )
    fig_cat.update_layout(xaxis_tickangle=-45, height=450)
    st.plotly_chart(fig_cat, use_container_width=True)

    st.markdown("### 🔤 Most frequent words (after preprocessing)")
    freq_df = corpus_word_frequency(df, top_n=20)
    fig_freq = px.bar(
        freq_df,
        x="count",
        y="word",
        orientation="h",
        title="Top 20 Corpus Words",
        color="count",
        color_continuous_scale="Viridis",
    )
    fig_freq.update_layout(yaxis={"categoryorder": "total ascending"}, height=500)
    st.plotly_chart(fig_freq, use_container_width=True)

    st.markdown("### ⭐ Rating distribution")
    rating_df = df["rating"].value_counts().sort_index().reset_index()
    rating_df.columns = ["rating", "count"]
    st.plotly_chart(
        px.bar(rating_df, x="rating", y="count", title="Star ratings in dataset"),
        use_container_width=True,
    )

elif page == "🔍 Similar Reviews":
    st.markdown('<p class="main-header">🔍 Cosine Similarity Engine</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Find the most similar reviews in the dataset using TF-IDF vectors</p>',
        unsafe_allow_html=True,
    )

    query = st.text_area(
        "Review to compare against the dataset",
        height=120,
        placeholder="Paste a review to find similar ones...",
    )
    top_k = st.slider("Number of similar reviews", 1, 10, 3)

    if st.button("🔎 Find similar reviews", type="primary") and query.strip():
        results = find_similar_reviews(
            query, tfidf_vectorizer, tfidf_matrix, df, top_k=top_k
        )

        if not results.empty:
            best = results.iloc[0]
            st.markdown("### 🎯 Best match")
            g1, g2 = st.columns([1, 2])
            with g1:
                st.plotly_chart(similarity_gauge(best["similarity"]), use_container_width=True)
            with g2:
                st.markdown(f"**{best['doc_id']}** · {best['product']}")
                st.markdown(
                    sentiment_badge(best["sentiment_label"]),
                    unsafe_allow_html=True,
                )
                st.write(best["review_text"])

            st.markdown(f"### 📋 Top {top_k} similar reviews")
            for _, row in results.iterrows():
                with st.container(border=True):
                    hc1, hc2 = st.columns([3, 1])
                    with hc1:
                        st.markdown(f"**#{row['rank']} — {row['doc_id']}** · {row['product']}")
                    with hc2:
                        st.metric("Similarity", f"{row['similarity']:.4f}")
                    st.progress(min(float(row["similarity"]), 1.0))
                    st.caption(
                        f"Ground truth: {row['sentiment_label']} · Rating: {row['rating']}"
                    )
                    st.write(row["review_text"])
    elif st.button("🔎 Find similar reviews", type="primary"):
        st.warning("Please enter text to search.")
