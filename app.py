"""Flask web application for the Fake News Detection dashboard."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Dict, List

from flask import Flask, jsonify, render_template, request, send_from_directory

PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
LITE_MODEL_PATH = MODELS_DIR / "lite_model.json"
JOBLIB_MODEL_PATH = MODELS_DIR / "fake_news_pipeline.joblib"

app = Flask(
    __name__,
    template_folder=str(PROJECT_ROOT / "templates"),
    static_folder=str(PROJECT_ROOT / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB upload limit

_predictor = None
_predictor_engine = "unloaded"


def get_predictor():
    global _predictor, _predictor_engine
    if _predictor is None:
        if LITE_MODEL_PATH.exists():
            from src.lite_predictor import FakeNewsLitePredictor

            _predictor = FakeNewsLitePredictor(model_path=LITE_MODEL_PATH)
            _predictor_engine = "lite-stdlib"
        else:
            from src.predict import FakeNewsPredictor

            _predictor = FakeNewsPredictor(model_path=JOBLIB_MODEL_PATH)
            _predictor_engine = "sklearn"
    return _predictor


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


@app.route("/")
def index():
    metrics = _read_json(REPORTS_DIR / "metrics.json", {})
    return render_template("index.html", metrics=metrics)


@app.route("/api/health", methods=["GET"])
def api_health():
    model_exists = LITE_MODEL_PATH.exists() or JOBLIB_MODEL_PATH.exists()
    engine = "lite-stdlib" if LITE_MODEL_PATH.exists() else ("sklearn" if JOBLIB_MODEL_PATH.exists() else "missing")
    metadata = _read_json(MODELS_DIR / "model_metadata.json", {})
    return jsonify(
        {
            "status": "ok" if model_exists else "model_missing",
            "model_loaded": model_exists,
            "engine": engine,
            "best_model_name": metadata.get("best_model_name"),
            "trained_at": metadata.get("trained_at"),
        }
    )


@app.route("/api/metrics", methods=["GET"])
def api_metrics():
    metrics = _read_json(REPORTS_DIR / "metrics.json")
    if not metrics:
        return jsonify({"error": "No training metrics found. Run `python -m src.train` first."}), 404
    return jsonify(metrics)


@app.route("/api/samples", methods=["GET"])
def api_samples():
    samples = _read_json(REPORTS_DIR / "sample_articles.json", [])
    return jsonify({"samples": samples})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    title = str(payload.get("title", "") or "").strip()
    text = str(payload.get("text", "") or "").strip()

    if not title and not text:
        return jsonify({"error": "Please enter a headline or article text to analyze."}), 400

    try:
        predictor = get_predictor()
        result = predictor.predict(text=text, title=title)
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503


@app.route("/api/batch", methods=["POST"])
def api_batch():
    """Accept either JSON {items: [...]} or multipart CSV file upload."""
    items: List[Dict[str, str]] = []

    if request.content_type and "multipart/form-data" in request.content_type:
        uploaded = request.files.get("file")
        if uploaded is None or not uploaded.filename:
            return jsonify({"error": "No CSV file uploaded."}), 400
        try:
            content = uploaded.read().decode("utf-8-sig", errors="replace")
            reader = csv.DictReader(io.StringIO(content))
            if not reader.fieldnames:
                return jsonify({"error": "Uploaded CSV file is empty or has no header row."}), 400
            fields_lower = {f.strip().lower(): f for f in reader.fieldnames}
            title_col = fields_lower.get("title") or fields_lower.get("headline")
            text_col = (
                fields_lower.get("text")
                or fields_lower.get("content")
                or fields_lower.get("article")
                or fields_lower.get("body")
            )
            if not text_col and not title_col:
                return jsonify(
                    {
                        "error": "CSV must contain at least a 'text' (or 'content'/'article') or 'title' column."
                    }
                ), 400
            for row in reader:
                if len(items) >= 200:
                    break
                items.append(
                    {
                        "title": str(row.get(title_col, "") or "") if title_col else "",
                        "text": str(row.get(text_col, "") or "") if text_col else "",
                    }
                )
        except Exception as exc:
            return jsonify({"error": f"Failed to parse CSV: {exc}"}), 400
    else:
        payload = request.get_json(silent=True) or {}
        raw_items = payload.get("items", [])
        if isinstance(raw_items, str):
            for line in raw_items.splitlines():
                line = line.strip()
                if line:
                    items.append({"title": "", "text": line})
        elif isinstance(raw_items, list):
            for entry in raw_items[:200]:
                if isinstance(entry, str):
                    items.append({"title": "", "text": entry})
                elif isinstance(entry, dict):
                    items.append(
                        {
                            "title": str(entry.get("title", "") or ""),
                            "text": str(entry.get("text", "") or ""),
                        }
                    )

    if not items:
        return jsonify({"error": "Please provide at least one headline or article."}), 400

    try:
        predictor = get_predictor()
        results = predictor.predict_batch(items)
        summary = {
            "total": len(results),
            "ok": sum(1 for r in results if r["status"] == "ok"),
            "fake_count": sum(1 for r in results if r.get("label") == "FAKE"),
            "real_count": sum(1 for r in results if r.get("label") == "REAL"),
            "uncertain_count": sum(1 for r in results if r.get("verdict") == "UNCERTAIN"),
        }
        return jsonify({"summary": summary, "results": results})
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503


@app.route("/reports/<path:filename>", methods=["GET"])
def serve_report_asset(filename: str):
    allowed_ext = {".png", ".jpg", ".jpeg", ".svg", ".json"}
    if Path(filename).suffix.lower() not in allowed_ext:
        return jsonify({"error": "Unsupported file type."}), 403
    return send_from_directory(REPORTS_DIR, filename)


if __name__ == "__main__":
    import os

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    print(f"Starting Fake News Detection server on http://{host}:{port}")
    app.run(host=host, port=port, debug=False)
