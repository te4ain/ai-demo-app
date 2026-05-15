"""
Model loading and inference for sentiment analysis, summarization, and NER.
Uses HuggingFace transformers pipelines with Streamlit caching.
"""

import streamlit as st
from transformers import pipeline


@st.cache_resource
def load_sentiment_model():
    """Load DistilBERT fine-tuned on SST-2 for sentiment analysis."""
    return pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
    )


@st.cache_resource
def load_summarizer():
    """Load DistilBART fine-tuned on CNN/DailyMail for summarization."""
    return pipeline(
        "summarization",
        model="sshleifer/distilbart-cnn-12-6",
    )


@st.cache_resource
def load_ner_model():
    """Load BERT fine-tuned for Named Entity Recognition."""
    return pipeline(
        "ner",
        model="dslim/bert-base-NER",
        aggregation_strategy="simple",
    )


def analyze_sentiment(text: str) -> dict:
    """
    Analyze sentiment of the given text.

    Returns:
        dict with 'label' (POSITIVE/NEGATIVE) and 'score' (float 0-1).
    """
    model = load_sentiment_model()
    result = model(text, truncation=True, max_length=512)[0]
    return {"label": result["label"], "score": result["score"]}


def summarize_text(text: str, max_length: int = 150, min_length: int = 30) -> str:
    """
    Summarize the given text.

    Args:
        text: Input text to summarize.
        max_length: Maximum length of the summary in tokens.
        min_length: Minimum length of the summary in tokens.

    Returns:
        Summary string.
    """
    model = load_summarizer()
    result = model(
        text,
        max_length=max_length,
        min_length=min_length,
        do_sample=False,
        truncation=True,
    )
    return result[0]["summary_text"]


def extract_entities(text: str) -> list[dict]:
    """
    Extract named entities from the given text.

    Returns:
        List of dicts with 'entity_group', 'word', 'score', 'start', 'end'.
    """
    model = load_ner_model()
    results = model(text)
    entities = []
    for ent in results:
        entities.append({
            "entity_group": ent["entity_group"],
            "word": ent["word"],
            "score": float(ent["score"]),
            "start": int(ent["start"]),
            "end": int(ent["end"]),
        })
    return entities
