"""
AI Text Analyzer — Sentiment, Summarization, and Named Entity Recognition.
Built with Streamlit and HuggingFace Transformers.
"""

import streamlit as st

from models import (
    analyze_sentiment,
    extract_entities,
    summarize_text,
)
from utils import (
    create_confidence_chart,
    create_entity_legend,
    format_entities_html,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Text Analyzer",
    page_icon="🔍",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("AI Text Analyzer")
    st.markdown("---")

    st.subheader("Models Used")
    st.markdown(
        """
        | Task | Model |
        |------|-------|
        | Sentiment | [distilbert-sst2](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english) |
        | Summarization | [distilbart-cnn](https://huggingface.co/sshleifer/distilbart-cnn-12-6) |
        | NER | [bert-base-NER](https://huggingface.co/dslim/bert-base-NER) |
        """
    )

    st.markdown("---")
    st.subheader("About")
    st.markdown(
        "This app demonstrates three core NLP capabilities using "
        "state-of-the-art transformer models from HuggingFace. "
        "All inference runs locally — no API keys required."
    )
    st.markdown("---")
    st.caption("Built with Streamlit + HuggingFace Transformers")

# ---------------------------------------------------------------------------
# Main area — tabs
# ---------------------------------------------------------------------------
tab_sentiment, tab_summary, tab_ner = st.tabs(
    ["Sentiment Analysis", "Text Summarization", "Named Entity Recognition"]
)

# ---- Sentiment Analysis ---------------------------------------------------
with tab_sentiment:
    st.header("Sentiment Analysis")
    st.markdown("Determine whether a piece of text is **positive** or **negative**.")

    sentiment_text = st.text_area(
        "Enter text to analyze:",
        height=150,
        placeholder="Type or paste your text here...",
        key="sentiment_input",
    )

    if st.button("Analyze Sentiment", type="primary", key="btn_sentiment"):
        if not sentiment_text.strip():
            st.warning("Please enter some text first.")
        else:
            with st.spinner("Analyzing sentiment..."):
                result = analyze_sentiment(sentiment_text)

            label = result["label"]
            score = result["score"]

            # Color-coded result
            color = "#2ecc71" if label == "POSITIVE" else "#e74c3c"
            st.markdown(
                f'<h2 style="color: {color};">{label} '
                f'<span style="font-size: 0.6em;">({score:.1%} confidence)</span></h2>',
                unsafe_allow_html=True,
            )

            # Confidence chart
            fig = create_confidence_chart(label, score)
            st.plotly_chart(fig, use_container_width=True)

# ---- Text Summarization ---------------------------------------------------
with tab_summary:
    st.header("Text Summarization")
    st.markdown("Paste a long piece of text and get a concise summary.")

    summary_text = st.text_area(
        "Enter text to summarize:",
        height=250,
        placeholder="Paste a news article, essay, or any long text...",
        key="summary_input",
    )

    col1, col2 = st.columns(2)
    with col1:
        max_len = st.slider("Max summary length (tokens)", 50, 300, 150, step=10)
    with col2:
        min_len = st.slider("Min summary length (tokens)", 10, 100, 30, step=5)

    if st.button("Summarize", type="primary", key="btn_summary"):
        if not summary_text.strip():
            st.warning("Please enter some text first.")
        elif len(summary_text.split()) < 30:
            st.warning("Text is too short to summarize. Provide at least 30 words.")
        else:
            with st.spinner("Generating summary..."):
                summary = summarize_text(summary_text, max_length=max_len, min_length=min_len)

            st.subheader("Summary")
            st.success(summary)

            # Length comparison
            orig_len = len(summary_text)
            summ_len = len(summary)
            reduction = (1 - summ_len / orig_len) * 100

            m1, m2, m3 = st.columns(3)
            m1.metric("Original Length", f"{orig_len:,} chars")
            m2.metric("Summary Length", f"{summ_len:,} chars")
            m3.metric("Reduction", f"{reduction:.0f}%")

# ---- Named Entity Recognition ---------------------------------------------
with tab_ner:
    st.header("Named Entity Recognition")
    st.markdown("Identify and highlight **people**, **organizations**, **locations**, and more.")

    # Legend
    st.markdown(create_entity_legend(), unsafe_allow_html=True)
    st.markdown("")

    ner_text = st.text_area(
        "Enter text to analyze:",
        height=150,
        placeholder="e.g. Apple Inc. was founded by Steve Jobs in Cupertino, California.",
        key="ner_input",
    )

    if st.button("Extract Entities", type="primary", key="btn_ner"):
        if not ner_text.strip():
            st.warning("Please enter some text first.")
        else:
            with st.spinner("Extracting entities..."):
                entities = extract_entities(ner_text)

            if not entities:
                st.info("No named entities found in the text.")
            else:
                st.subheader("Highlighted Text")
                html = format_entities_html(ner_text, entities)
                st.markdown(html, unsafe_allow_html=True)

                st.subheader("Entities Found")
                for ent in entities:
                    st.markdown(
                        f"- **{ent['word']}** — {ent['entity_group']} "
                        f"(confidence: {ent['score']:.1%})"
                    )
