"""
Helper functions for formatting entities and creating charts.
"""

import plotly.graph_objects as go

# Color map for NER entity types
ENTITY_COLORS = {
    "PER": "#ff6b6b",
    "ORG": "#4ecdc4",
    "LOC": "#45b7d1",
    "MISC": "#f9ca24",
}

ENTITY_LABELS = {
    "PER": "Person",
    "ORG": "Organization",
    "LOC": "Location",
    "MISC": "Miscellaneous",
}


def format_entities_html(text: str, entities: list[dict]) -> str:
    """
    Create HTML with highlighted entities using colored labels.

    Args:
        text: Original input text.
        entities: List of entity dicts from extract_entities().

    Returns:
        HTML string with highlighted entities.
    """
    if not entities:
        return f"<p>{text}</p>"

    # Sort entities by start position in reverse so we can insert HTML
    # without shifting indices.
    sorted_entities = sorted(entities, key=lambda e: e["start"], reverse=True)

    html_text = text
    for ent in sorted_entities:
        start = ent["start"]
        end = ent["end"]
        label = ent["entity_group"]
        color = ENTITY_COLORS.get(label, "#a29bfe")
        display_label = ENTITY_LABELS.get(label, label)

        badge = (
            f'<span style="'
            f"background-color: {color};"
            f"color: #fff;"
            f"padding: 2px 6px;"
            f"border-radius: 4px;"
            f"margin: 0 2px;"
            f"font-weight: 600;"
            f'">'
            f"{html_text[start:end]}"
            f'<sup style="font-size: 0.7em; margin-left: 4px;">{display_label}</sup>'
            f"</span>"
        )
        html_text = html_text[:start] + badge + html_text[end:]

    return f'<div style="line-height: 2.2; font-size: 1.1em;">{html_text}</div>'


def create_confidence_chart(label: str, score: float) -> go.Figure:
    """
    Create a Plotly horizontal bar chart showing confidence scores.

    For binary sentiment (POSITIVE/NEGATIVE), shows both bars.

    Args:
        label: Predicted sentiment label.
        score: Confidence score for the predicted label.

    Returns:
        Plotly Figure object.
    """
    if label == "POSITIVE":
        labels = ["Positive", "Negative"]
        scores = [score, 1 - score]
        colors = ["#2ecc71", "#e74c3c"]
    else:
        labels = ["Negative", "Positive"]
        scores = [score, 1 - score]
        colors = ["#e74c3c", "#2ecc71"]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{s:.1%}" for s in scores],
            textposition="auto",
            textfont=dict(size=14, color="white"),
        )
    )

    fig.update_layout(
        xaxis=dict(range=[0, 1], title="Confidence", tickformat=".0%"),
        yaxis=dict(title=""),
        height=180,
        margin=dict(l=10, r=10, t=10, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#fafafa"),
    )

    return fig


def create_entity_legend() -> str:
    """Create an HTML legend for entity colors."""
    items = []
    for key, color in ENTITY_COLORS.items():
        display = ENTITY_LABELS.get(key, key)
        items.append(
            f'<span style="'
            f"background-color: {color};"
            f"color: #fff;"
            f"padding: 3px 10px;"
            f"border-radius: 4px;"
            f"margin-right: 8px;"
            f"font-size: 0.85em;"
            f'">{display}</span>'
        )
    return " ".join(items)
