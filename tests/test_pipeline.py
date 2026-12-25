"""Unit and integration tests for the Fake News Detection project."""

from __future__ import annotations

import pandas as pd
import pytest

from app import app
from src.data_loader import validate_and_clean_schema
from src.preprocess import clean_text, combine_title_and_text, extract_style_features


def test_clean_text_removes_urls_html_and_stopwords():
    raw = "<p>Breaking News!! Visit https://example.com for the TRUTH about 2026.</p>"
    cleaned = clean_text(raw)
    assert "http" not in cleaned
    assert "example" not in cleaned
    assert "<p>" not in cleaned
    assert "breaking" in cleaned
    assert "news" in cleaned
    assert "truth" in cleaned
    assert "the" not in cleaned.split()


def test_combine_title_and_text_handles_missing_fields():
    assert combine_title_and_text("Headline", "Body text") == "Headline. Body text"
    assert combine_title_and_text(None, "Only body") == "Only body"
    assert combine_title_and_text("Only title", None) == "Only title"


def test_extract_style_features_detects_sensational_cues():
    style = extract_style_features(
        "SHOCKING BOMBSHELL EXPOSED!!!",
        "You won't believe this secret cover-up! Share before it's deleted!",
    )
    assert style["word_count"] > 10
    assert style["exclamation_count"] >= 4
    assert style["all_caps_words"] >= 3
    assert "shocking" in style["clickbait_cues"]
    assert style["sensationalism_score"] >= 50


def test_validate_and_clean_schema_drops_duplicates_and_bad_labels():
    df = pd.DataFrame(
        [
            {"title": "Real One", "text": "The central bank adjusted interest rates today after policy review.", "label": "REAL"},
            {"title": "Real One", "text": "The central bank adjusted interest rates today after policy review.", "label": "REAL"},
            {"title": "Bad Label", "text": "Some valid article content that should be removed due to label.", "label": "UNKNOWN"},
            {"title": "", "text": "", "label": "FAKE"},
            {"title": "Short", "text": "Hi", "label": "FAKE"},
            {"title": "Fake One", "text": "Secret aliens reportedly signed an exclusive trade deal on Mars yesterday.", "label": "FAKE"},
        ]
    )
    cleaned, summary = validate_and_clean_schema(df)
    assert len(cleaned) == 2
    assert summary["dropped_duplicate_rows"] == 1
    assert summary["dropped_invalid_label_rows"] == 1
    assert summary["dropped_empty_content_rows"] == 1
    assert summary["dropped_very_short_rows"] == 1
    assert summary["real_count"] == 1
    assert summary["fake_count"] == 1


def test_flask_health_and_predict_endpoints():
    client = app.test_client()
    health = client.get("/api/health")
    assert health.status_code == 200
    health_data = health.get_json()
    assert health_data["model_loaded"] is True

    # Empty request returns 400
    bad = client.post("/api/predict", json={"title": "", "text": ""})
    assert bad.status_code == 400

    # Valid prediction request returns complete schema
    resp = client.post(
        "/api/predict",
        json={
            "title": "Federal Reserve Holds Interest Rates Steady After Policy Meeting",
            "text": (
                "The Federal Reserve announced Wednesday that it will keep its benchmark interest rate "
                "unchanged as officials monitor inflation data and labor market reports ahead of the next "
                "quarterly forecast. Economists surveyed by Reuters said the decision matched expectations."
            ),
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["label"] in {"REAL", "FAKE"}
    assert 0.0 <= data["fake_probability"] <= 1.0
    assert 0.0 <= data["real_probability"] <= 1.0
    assert abs((data["fake_probability"] + data["real_probability"]) - 1.0) < 0.01
    assert isinstance(data["fake_signals"], list)
    assert isinstance(data["real_signals"], list)
    assert "style_features" in data


def test_flask_batch_endpoint():
    client = app.test_client()
    resp = client.post(
        "/api/batch",
        json={
            "items": [
                {
                    "title": "Senate Passes Bipartisan Infrastructure Funding Bill",
                    "text": "Lawmakers voted in favor of a five-year transportation package allocating federal funds to bridges, transit systems, and broadband upgrades.",
                },
                {
                    "title": "SHOCKING Secret Miracle Cure Governments Are Hiding From You!",
                    "text": "Anonymous insiders claim doctors hate this simple trick that cures every illness overnight without evidence.",
                },
            ]
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["summary"]["total"] == 2
    assert data["summary"]["ok"] == 2
    assert len(data["results"]) == 2


def test_flask_metrics_endpoint():
    client = app.test_client()
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "best_model_name" in data
    assert len(data["models"]) >= 4
    assert len(data["slice_analysis"]) >= 1


def test_lite_predictor_matches_sklearn_pipeline():
    import json
    from pathlib import Path
    from src.lite_predictor import FakeNewsLitePredictor
    from src.predict import FakeNewsPredictor

    sklearn_pred = FakeNewsPredictor()
    lite_pred = FakeNewsLitePredictor()

    samples_path = Path(__file__).resolve().parent.parent / "reports" / "sample_articles.json"
    samples = json.loads(samples_path.read_text(encoding="utf-8"))
    for s in samples:
        a = sklearn_pred.predict(text=s["text"], title=s["title"])
        b = lite_pred.predict(text=s["text"], title=s["title"])
        assert a["label"] == b["label"]
        assert abs(a["fake_probability"] - b["fake_probability"]) < 1e-3
        assert abs(a["real_probability"] - b["real_probability"]) < 1e-3
        assert [t["term"] for t in a["fake_signals"]] == [t["term"] for t in b["fake_signals"]]
        assert [t["term"] for t in a["real_signals"]] == [t["term"] for t in b["real_signals"]]

