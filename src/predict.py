"""Model inference, word-level explainability, and CLI prediction interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np

from src.preprocess import clean_text, combine_title_and_text, extract_style_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "fake_news_pipeline.joblib"
DEFAULT_EXPLAINER_PATH = PROJECT_ROOT / "models" / "explainer_weights.json"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"


def _extract_linear_coef(estimator: Any) -> np.ndarray | None:
    """Extract linear feature weights from a classifier or CalibratedClassifierCV."""
    if hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_)
        return coef[0] if coef.ndim == 2 else coef
    if hasattr(estimator, "calibrated_classifiers_"):
        coefs = []
        for cal_clf in estimator.calibrated_classifiers_:
            base = getattr(cal_clf, "estimator", None) or getattr(cal_clf, "base_estimator", None)
            if base is not None and hasattr(base, "coef_"):
                c = np.asarray(base.coef_)
                coefs.append(c[0] if c.ndim == 2 else c)
        if coefs:
            return np.mean(coefs, axis=0)
    if hasattr(estimator, "feature_log_prob_"):
        # MultinomialNB log-odds difference: P(w|FAKE) - P(w|REAL)
        lp = np.asarray(estimator.feature_log_prob_)
        if lp.shape[0] >= 2:
            return lp[1] - lp[0]
    return None


class FakeNewsPredictor:
    """Loads the trained pipeline and provides explainable predictions."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {model_path}. Run `python -m src.train` first."
            )
        self.model_path = model_path
        self.pipeline = joblib.load(model_path)
        self.vectorizer = self.pipeline.named_steps["tfidf"]
        self.classifier = self.pipeline.named_steps["clf"]
        self.feature_names = self.vectorizer.get_feature_names_out()
        self.coef = _extract_linear_coef(self.classifier)

        self.metadata: Dict[str, Any] = {}
        if metadata_path.exists():
            self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    def predict(
        self,
        text: str,
        title: str = "",
        top_k_terms: int = 8,
    ) -> Dict[str, Any]:
        """Classify a news article and explain key contributing terms."""
        combined_raw = combine_title_and_text(title, text)
        style = extract_style_features(title, text)
        cleaned = clean_text(combined_raw)

        if not cleaned or style["word_count"] < 3:
            raise ValueError("Please provide at least a short headline or sentence (3+ words).")

        probs = self.pipeline.predict_proba([cleaned])[0]
        real_prob = float(probs[0])
        fake_prob = float(probs[1])
        pred_class = 1 if fake_prob >= 0.5 else 0
        confidence = max(real_prob, fake_prob)

        if 0.40 <= fake_prob <= 0.60:
            verdict = "UNCERTAIN"
        elif pred_class == 1:
            verdict = "LIKELY FAKE"
        else:
            verdict = "LIKELY REAL"

        label = "FAKE" if pred_class == 1 else "REAL"
        if confidence >= 0.85:
            confidence_band = "High"
        elif confidence >= 0.65:
            confidence_band = "Moderate"
        else:
            confidence_band = "Low"

        fake_signals: List[Dict[str, Any]] = []
        real_signals: List[Dict[str, Any]] = []
        if self.coef is not None:
            vec = self.vectorizer.transform([cleaned])
            nonzero_idx = vec.nonzero()[1]
            contributions = []
            for idx in nonzero_idx:
                tfidf_val = float(vec[0, idx])
                weight = float(self.coef[idx])
                contrib = tfidf_val * weight
                contributions.append((str(self.feature_names[idx]), contrib, tfidf_val, weight))

            fake_sorted = sorted(
                (c for c in contributions if c[1] > 0), key=lambda x: x[1], reverse=True
            )[:top_k_terms]
            real_sorted = sorted(
                (c for c in contributions if c[1] < 0), key=lambda x: x[1]
            )[:top_k_terms]

            fake_signals = [
                {
                    "term": term,
                    "contribution": round(contrib, 4),
                    "tfidf": round(tfidf_val, 4),
                }
                for term, contrib, tfidf_val, _ in fake_sorted
            ]
            real_signals = [
                {
                    "term": term,
                    "contribution": round(abs(contrib), 4),
                    "tfidf": round(tfidf_val, 4),
                }
                for term, contrib, tfidf_val, _ in real_sorted
            ]

        warnings: List[str] = []
        if style["word_count"] < 25:
            warnings.append(
                "Very short input detected (<25 words). Model accuracy is highest on full articles."
            )
        if verdict == "UNCERTAIN":
            warnings.append(
                "Probability is close to 50%. Cross-check with reputable primary news sources."
            )

        return {
            "label": label,
            "verdict": verdict,
            "fake_probability": round(fake_prob, 4),
            "real_probability": round(real_prob, 4),
            "confidence": round(confidence, 4),
            "confidence_band": confidence_band,
            "model_name": self.metadata.get("best_model_name", "Unknown"),
            "fake_signals": fake_signals,
            "real_signals": real_signals,
            "style_features": style,
            "warnings": warnings,
            "cleaned_token_count": len(cleaned.split()),
        }

    def predict_batch(self, items: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """Classify multiple items with {title, text} dicts."""
        results = []
        for idx, item in enumerate(items):
            title = str(item.get("title", "") or "")
            text = str(item.get("text", "") or "")
            try:
                res = self.predict(text=text, title=title, top_k_terms=5)
                res["index"] = idx
                res["title"] = title
                res["preview"] = (text[:140] + "...") if len(text) > 140 else text
                res["status"] = "ok"
            except ValueError as exc:
                res = {
                    "index": idx,
                    "title": title,
                    "preview": (text[:140] + "...") if len(text) > 140 else text,
                    "status": "error",
                    "error": str(exc),
                }
            results.append(res)
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict whether a news article is Fake or Real.")
    parser.add_argument("--title", type=str, default="", help="Optional article headline.")
    parser.add_argument("--text", type=str, required=True, help="Article text to classify.")
    args = parser.parse_args()

    predictor = FakeNewsPredictor()
    result = predictor.predict(text=args.text, title=args.title)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
