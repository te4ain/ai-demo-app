# AI Text Analyzer

A multi-feature NLP demo app built with Streamlit and HuggingFace Transformers. Performs sentiment analysis, text summarization, and named entity recognition — all running locally with no API keys required.

![Screenshot](assets/screenshot.png)

## Live Demo

> [Try it on HuggingFace Spaces](https://huggingface.co/spaces/boujeepants24/ai-text-analyzer) *(coming soon)*

## Features

- **Sentiment Analysis** — Classify text as positive or negative with confidence scores and an interactive chart.
- **Text Summarization** — Condense long articles into concise summaries with adjustable length controls.
- **Named Entity Recognition** — Detect and highlight people, organizations, locations, and more with color-coded labels.
- Dark-themed UI with responsive layout.

## Models

| Task | Model | Source |
|------|-------|--------|
| Sentiment | `distilbert-base-uncased-finetuned-sst-2-english` | [HuggingFace](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english) |
| Summarization | `sshleifer/distilbart-cnn-12-6` | [HuggingFace](https://huggingface.co/sshleifer/distilbart-cnn-12-6) |
| NER | `dslim/bert-base-NER` | [HuggingFace](https://huggingface.co/dslim/bert-base-NER) |

## Tech Stack

- **Frontend**: Streamlit
- **ML**: HuggingFace Transformers, PyTorch
- **Charts**: Plotly
- **Language**: Python 3.10+

## Setup

```bash
# Clone the repo
git clone https://github.com/boujeepants24/ai-demo-app.git
cd ai-demo-app

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## Project Structure

```
ai-demo-app/
├── app.py              # Main Streamlit application
├── models.py           # Model loading and inference
├── utils.py            # Formatting and chart helpers
├── requirements.txt    # Python dependencies
├── .streamlit/
│   └── config.toml     # Streamlit theme config
└── README.md
```

## License

MIT
