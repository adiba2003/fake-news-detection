"""Zero-dependency pure-Python inference engine matching scikit-learn TF-IDF + linear models.

Uses only the Python standard library (`json`, `math`, `pathlib`, `re`) so web deployments
like Vercel stay tiny (<15 MB) with instant cold starts and no numpy/scipy/sklearn footprint.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from src.preprocess import clean_text, combine_title_and_text, extract_style_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LITE_MODEL_PATH = PROJECT_ROOT / "models" / "lite_model.json"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

# Matches scikit-learn TfidfVectorizer default token_pattern=r"(?u)\b\w\w+\b"
_TOKEN_RE = re.compile(r"\b\w\w+\b")


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _compute_positive_prob(score: float, loss: str) -> float:
    """Exact match to scikit-learn linear classifier predict_proba."""
    if loss == "modified_huber":
        # sklearn SGDClassifier._predict_proba_lr / modified_huber formula
        return min(max((score + 1.0) / 2.0, 0.0), 1.0)
    # Standard logistic / log_loss / calibrated linear decision function
    return _sigmoid(score)


class FakeNewsLitePredictor:
    """Pure-Python predictor loading models/lite_model.json."""

    def __init__(
        self,
        model_path: Path = DEFAULT_LITE_MODEL_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Lite model not found at {model_path}.")

        payload = json.loads(model_path.read_text(encoding="utf-8"))
        self.model_path = model_path
        self.model_name: str = str(payload.get("model_name", "SGD (Modified Huber)"))
        self.loss: str = str(payload.get("loss", "modified_huber"))
        self.intercept: float = float(payload.get("intercept", 0.0))
        self.sublinear_tf: bool = bool(payload.get("sublinear_tf", True))
        self.norm: str | None = payload.get("norm", "l2")
        ngram_range = payload.get("ngram_range", [1, 2])
        self.min_n: int = int(ngram_range[0])
        self.max_n: int = int(ngram_range[1])
        # term -> [idf, coef]
        self.terms: Dict[str, List[float]] = payload["terms"]

        self.metadata: Dict[str, Any] = {}
        if metadata_path.exists():
            self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    def _vectorize(self, cleaned: str) -> Dict[str, float]:
        tokens = _TOKEN_RE.findall(cleaned)
        if not tokens:
            return {}

        counts: Counter[str] = Counter()
        num_tokens = len(tokens)
        for n in range(self.min_n, self.max_n + 1):
            if n == 1:
                for tok in tokens:
                    if tok in self.terms:
                        counts[tok] += 1
            else:
                for i in range(num_tokens - n + 1):
                    gram = " ".join(tokens[i : i + n])
                    if gram in self.terms:
                        counts[gram] += 1

        if not counts:
            return {}

        tfidf: Dict[str, float] = {}
        sq_sum = 0.0
        for term, cnt in counts.items():
            tf = (1.0 + math.log(cnt)) if self.sublinear_tf else float(cnt)
            val = tf * self.terms[term][0]
            tfidf[term] = val
            sq_sum += val * val

        if self.norm == "l2" and sq_sum > 0.0:
            inv_norm = 1.0 / math.sqrt(sq_sum)
            for term in tfidf:
                tfidf[term] *= inv_norm

        return tfidf

    def predict(
        self,
        text: str,
        title: str = "",
        top_k_terms: int = 8,
    ) -> Dict[str, Any]:
        combined_raw = combine_title_and_text(title, text)
        style = extract_style_features(title, text)
        cleaned = clean_text(combined_raw)

        if not cleaned or style["word_count"] < 3:
            raise ValueError("Please provide at least a short headline or sentence (3+ words).")

        vec = self._vectorize(cleaned)
        score = self.intercept
        contributions = []
        for term, tfidf_val in vec.items():
            weight = self.terms[term][1]
            contrib = tfidf_val * weight
            score += contrib
            contributions.append((term, contrib, tfidf_val))

        fake_prob = _compute_positive_prob(score, self.loss)
        real_prob = 1.0 - fake_prob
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

        fake_sorted = sorted((c for c in contributions if c[1] > 0), key=lambda x: x[1], reverse=True)[:top_k_terms]
        real_sorted = sorted((c for c in contributions if c[1] < 0), key=lambda x: x[1])[:top_k_terms]

        fake_signals = [
            {"term": term, "contribution": round(contrib, 4), "tfidf": round(tfidf_val, 4)}
            for term, contrib, tfidf_val in fake_sorted
        ]
        real_signals = [
            {"term": term, "contribution": round(abs(contrib), 4), "tfidf": round(tfidf_val, 4)}
            for term, contrib, tfidf_val in real_sorted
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
            "model_name": self.metadata.get("best_model_name", self.model_name),
            "fake_signals": fake_signals,
            "real_signals": real_signals,
            "style_features": style,
            "warnings": warnings,
            "cleaned_token_count": len(cleaned.split()),
        }

    def predict_batch(self, items: List[Dict[str, str]]) -> List[Dict[str, Any]]:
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
