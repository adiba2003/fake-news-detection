"""End-to-end Fake News Detection training, evaluation, and reporting pipeline.

Follows ML best practices:
- Strict train/test split BEFORE fitting TF-IDF vectorizers (zero leakage).
- Compares a naive baseline + 4 text classifiers using identical splits & 5-fold CV.
- Reports Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, 95% bootstrap CI on F1,
  slice-based error analysis (by article length), inference latency, and model size.
- Saves the winning pipeline, metrics JSON, top n-gram features, and diagnostic plots.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data_loader import load_raw_dataset, validate_and_clean_schema
from src.predict import _extract_linear_coef
from src.preprocess import clean_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
RANDOM_STATE = 42

sns.set_theme(style="whitegrid", font_scale=1.0)
PALETTE = {
    "primary": "#2563EB",
    "fake": "#DC2626",
    "real": "#059669",
    "accent": "#7C3AED",
    "amber": "#D97706",
    "slate": "#475569",
    "muted": "#94A3B8",
}


def bootstrap_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = RANDOM_STATE,
) -> Tuple[float, float]:
    """Compute 95% bootstrap confidence interval for binary F1-score."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        scores[i] = f1_score(y_true[idx], y_pred[idx], zero_division=0)
    low, high = np.percentile(scores, [2.5, 97.5])
    return round(float(low), 4), round(float(high), 4)


def make_tfidf() -> TfidfVectorizer:
    """Create a fresh, unfitted TF-IDF vectorizer for inside-pipeline use."""
    return TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=30000,
        min_df=2,
        max_df=0.90,
        sublinear_tf=True,
        strip_accents="unicode",
    )


def build_candidate_models() -> Dict[str, Pipeline]:
    """Return baseline + linear/probabilistic text classifiers."""
    return {
        "Dummy Baseline": Pipeline(
            [
                ("tfidf", make_tfidf()),
                ("clf", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "Multinomial NB": Pipeline(
            [
                ("tfidf", make_tfidf()),
                ("clf", MultinomialNB(alpha=0.3)),
            ]
        ),
        "Logistic Regression": Pipeline(
            [
                ("tfidf", make_tfidf()),
                (
                    "clf",
                    LogisticRegression(
                        C=3.0,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Linear SVM (Calibrated)": Pipeline(
            [
                ("tfidf", make_tfidf()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        estimator=LinearSVC(
                            C=1.0,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                        method="sigmoid",
                        cv=5,
                    ),
                ),
            ]
        ),
        "SGD (Modified Huber)": Pipeline(
            [
                ("tfidf", make_tfidf()),
                (
                    "clf",
                    SGDClassifier(
                        loss="modified_huber",
                        alpha=1e-4,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def compute_slice_analysis(
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> List[Dict[str, Any]]:
    """Evaluate model performance across article-length slices."""
    bins = [0, 200, 600, 1500, 100000]
    labels = ["Short (5-200w)", "Medium (201-600w)", "Long (601-1500w)", "Very Long (1501+w)"]
    slices = pd.cut(df_test["word_count"], bins=bins, labels=labels, include_lowest=True)
    results = []
    for label in labels:
        mask = (slices == label).to_numpy()
        count = int(mask.sum())
        if count == 0:
            continue
        yt = y_true[mask]
        yp = y_pred[mask]
        ypr = y_prob[mask]
        auc = float(roc_auc_score(yt, ypr)) if len(np.unique(yt)) > 1 else None
        results.append(
            {
                "slice": label,
                "count": count,
                "accuracy": round(float(accuracy_score(yt, yp)), 4),
                "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
                "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
                "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
                "roc_auc": round(auc, 4) if auc is not None else None,
            }
        )
    return results


def plot_model_comparison(model_results: List[Dict[str, Any]], out_path: Path) -> None:
    """Bar chart comparing CV F1, Test F1 (with 95% CI), and Test ROC-AUC."""
    names = [r["name"] for r in model_results]
    cv_f1 = [r["cv_f1_mean"] for r in model_results]
    test_f1 = [r["test_f1"] for r in model_results]
    test_auc = [r["test_roc_auc"] for r in model_results]
    err_low = [r["test_f1"] - r["test_f1_ci95"][0] for r in model_results]
    err_high = [r["test_f1_ci95"][1] - r["test_f1"] for r in model_results]

    x = np.arange(len(names))
    w = 0.26

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=160)
    b1 = ax.bar(x - w, cv_f1, width=w, color=PALETTE["muted"], label="5-Fold CV F1")
    b2 = ax.bar(
        x,
        test_f1,
        width=w,
        color=PALETTE["primary"],
        yerr=[err_low, err_high],
        capsize=4,
        error_kw={"elinewidth": 1.2, "ecolor": "#1E293B"},
        label="Test F1 (95% CI)",
    )
    b3 = ax.bar(x + w, test_auc, width=w, color=PALETTE["real"], label="Test ROC-AUC")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                (bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#1E293B",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model Benchmark: 5-Fold CV F1, Test F1 (95% CI), and ROC-AUC", fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    cm_items: List[Tuple[str, np.ndarray]], out_path: Path
) -> None:
    """Grid of confusion matrices for non-dummy models."""
    n = len(cm_items)
    cols = 2
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(9.6, 4.1 * rows), dpi=160)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (name, cm) in zip(axes_flat, cm_items):
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        annot = np.array(
            [
                [f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)" for j in range(2)]
                for i in range(2)
            ]
        )
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=1,
            cbar=False,
            xticklabels=["Pred REAL", "Pred FAKE"],
            yticklabels=["True REAL", "True FAKE"],
            ax=ax,
            annot_kws={"fontsize": 10, "fontweight": "bold"},
        )
        ax.set_title(name, fontweight="bold", pad=8)

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.suptitle("Held-Out Test Confusion Matrices", fontweight="bold", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_curves(
    curve_data: List[Dict[str, Any]],
    y_test: np.ndarray,
    out_path: Path,
) -> None:
    """Side-by-side ROC and Precision-Recall curves."""
    colors = [PALETTE["slate"], PALETTE["amber"], PALETTE["primary"], PALETTE["real"], PALETTE["accent"]]
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11.2, 4.8), dpi=160)

    for idx, item in enumerate(curve_data):
        c = colors[idx % len(colors)]
        ls = "--" if item["name"] == "Dummy Baseline" else "-"
        lw = 1.4 if item["name"] == "Dummy Baseline" else 2.0
        fpr, tpr, _ = roc_curve(y_test, item["y_prob"])
        ax_roc.plot(fpr, tpr, linestyle=ls, linewidth=lw, color=c, label=f"{item['name']} ({item['roc_auc']:.3f})")

        prec, rec, _ = precision_recall_curve(y_test, item["y_prob"])
        ax_pr.plot(rec, prec, linestyle=ls, linewidth=lw, color=c, label=f"{item['name']} ({item['pr_auc']:.3f})")

    ax_roc.plot([0, 1], [0, 1], ":", color="#CBD5E1", linewidth=1)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curves (Test Set)", fontweight="bold")
    ax_roc.legend(loc="lower right", fontsize=8)
    ax_roc.spines["top"].set_visible(False)
    ax_roc.spines["right"].set_visible(False)

    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Curves (Test Set)", fontweight="bold")
    ax_pr.legend(loc="lower left", fontsize=8)
    ax_pr.spines["top"].set_visible(False)
    ax_pr.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_curve(
    curve_data: List[Dict[str, Any]],
    y_test: np.ndarray,
    out_path: Path,
) -> None:
    """Calibration reliability diagram for probabilistic models."""
    colors = [PALETTE["amber"], PALETTE["primary"], PALETTE["real"], PALETTE["accent"]]
    fig, ax = plt.subplots(figsize=(6.8, 5.2), dpi=160)
    ax.plot([0, 1], [0, 1], "--", color="#64748B", linewidth=1.2, label="Perfect calibration")

    idx = 0
    for item in curve_data:
        if item["name"] == "Dummy Baseline":
            continue
        prob_true, prob_pred = calibration_curve(y_test, item["y_prob"], n_bins=10, strategy="uniform")
        ax.plot(prob_pred, prob_true, marker="o", linewidth=1.8, markersize=5, color=colors[idx % len(colors)], label=item["name"])
        idx += 1

    ax.set_xlabel("Mean Predicted Fake Probability")
    ax.set_ylabel("Observed Fraction of Fake Articles")
    ax.set_title("Probability Calibration Curve (Test Set)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_top_features(
    top_fake: List[Dict[str, Any]],
    top_real: List[Dict[str, Any]],
    best_model_name: str,
    out_path: Path,
) -> None:
    """Diverging horizontal bar chart of top FAKE vs REAL indicative n-grams."""
    k = 15
    f_slice = top_fake[:k][::-1]
    r_slice = top_real[:k][::-1]

    fig, (ax_real, ax_fake) = plt.subplots(1, 2, figsize=(11.2, 5.6), dpi=160)

    ax_real.barh([d["term"] for d in r_slice], [d["weight"] for d in r_slice], color=PALETTE["real"])
    ax_real.set_title("Top REAL News Indicators", fontweight="bold", color=PALETTE["real"])
    ax_real.set_xlabel("Weight Magnitude (toward REAL)")
    ax_real.spines["top"].set_visible(False)
    ax_real.spines["right"].set_visible(False)

    ax_fake.barh([d["term"] for d in f_slice], [d["weight"] for d in f_slice], color=PALETTE["fake"])
    ax_fake.set_title("Top FAKE News Indicators", fontweight="bold", color=PALETTE["fake"])
    ax_fake.set_xlabel("Weight Magnitude (toward FAKE)")
    ax_fake.spines["top"].set_visible(False)
    ax_fake.spines["right"].set_visible(False)

    fig.suptitle(f"Most Influential N-Grams — {best_model_name}", fontweight="bold", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_training() -> Dict[str, Any]:
    """Execute the full training, evaluation, and artifact generation pipeline."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("FAKE NEWS DETECTION — TRAINING & EVALUATION PIPELINE")
    print("=" * 68)

    raw_df, source_name = load_raw_dataset()
    df, data_summary = validate_and_clean_schema(raw_df)
    data_summary["source"] = source_name

    print(
        f"[train] Loaded {data_summary['clean_rows']} unique articles "
        f"(REAL={data_summary['real_count']}, FAKE={data_summary['fake_count']}, "
        f"dropped duplicates={data_summary['dropped_duplicate_rows']}, "
        f"dropped invalid/empty={data_summary['dropped_invalid_label_rows'] + data_summary['dropped_empty_content_rows']})"
    )

    # Stateless per-document cleaning (safe before split — no corpus statistics fitted).
    df["cleaned"] = df["combined_raw"].map(clean_text)
    before_empty_clean = len(df)
    df = df[df["cleaned"].str.split().str.len() >= 3].reset_index(drop=True)
    data_summary["dropped_empty_after_clean"] = int(before_empty_clean - len(df))
    data_summary["final_rows"] = int(len(df))

    # Strict stratified split BEFORE fitting TF-IDF vectorizers or classifiers.
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df["target"],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    X_train = train_df["cleaned"].to_numpy()
    y_train = train_df["target"].to_numpy()
    X_test = test_df["cleaned"].to_numpy()
    y_test = test_df["target"].to_numpy()

    data_summary["train_rows"] = int(len(train_df))
    data_summary["test_rows"] = int(len(test_df))

    print(f"[train] Split: train={len(train_df)} (80%), test={len(test_df)} (20%)")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_candidate_models()

    model_results: List[Dict[str, Any]] = []
    fitted_pipelines: Dict[str, Pipeline] = {}
    curve_data: List[Dict[str, Any]] = []
    cm_items: List[Tuple[str, np.ndarray]] = []

    best_name = ""
    best_f1 = -1.0

    for name, pipeline in candidates.items():
        print(f"\n[train] Evaluating: {name} ...")
        t0 = time.perf_counter()
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1", n_jobs=1)
        pipeline.fit(X_train, y_train)
        train_time_s = time.perf_counter() - t0

        t_inf = time.perf_counter()
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        inf_ms_per_article = ((time.perf_counter() - t_inf) * 1000.0) / len(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        ci_low, ci_high = bootstrap_f1_ci(y_test, y_pred)
        roc_auc = float(roc_auc_score(y_test, y_prob))
        pr_auc = float(average_precision_score(y_test, y_prob))
        cm = confusion_matrix(y_test, y_pred)

        # Save temporarily to measure serialized model size cleanly
        tmp_model_path = MODELS_DIR / "_tmp_size.joblib"
        joblib.dump(pipeline, tmp_model_path)
        size_mb = tmp_model_path.stat().st_size / (1024 * 1024)
        tmp_model_path.unlink(missing_ok=True)

        result_entry = {
            "name": name,
            "cv_f1_mean": round(float(cv_scores.mean()), 4),
            "cv_f1_std": round(float(cv_scores.std()), 4),
            "test_accuracy": round(acc, 4),
            "test_precision": round(prec, 4),
            "test_recall": round(rec, 4),
            "test_f1": round(f1, 4),
            "test_f1_ci95": [ci_low, ci_high],
            "test_roc_auc": round(roc_auc, 4),
            "test_pr_auc": round(pr_auc, 4),
            "confusion_matrix": cm.tolist(),
            "train_time_sec": round(float(train_time_s), 2),
            "inference_ms_per_article": round(float(inf_ms_per_article), 4),
            "model_size_mb": round(float(size_mb), 2),
        }
        model_results.append(result_entry)
        fitted_pipelines[name] = pipeline
        curve_data.append(
            {
                "name": name,
                "y_prob": y_prob,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
            }
        )
        if name != "Dummy Baseline":
            cm_items.append((name, cm))
            if f1 > best_f1:
                best_f1 = f1
                best_name = name

        print(
            f"  CV F1={cv_scores.mean():.4f}±{cv_scores.std():.4f} | "
            f"Test Acc={acc:.4f} F1={f1:.4f} [{ci_low:.4f}, {ci_high:.4f}] | "
            f"ROC-AUC={roc_auc:.4f} PR-AUC={pr_auc:.4f} | {train_time_s:.1f}s"
        )

    best_pipeline = fitted_pipelines[best_name]
    best_entry = next(r for r in model_results if r["name"] == best_name)
    best_y_pred = best_pipeline.predict(X_test)
    best_y_prob = best_pipeline.predict_proba(X_test)[:, 1]
    slice_results = compute_slice_analysis(test_df, y_test, best_y_pred, best_y_prob)

    # Extract top FAKE and REAL n-grams from the winning model
    vectorizer = best_pipeline.named_steps["tfidf"]
    feature_names = vectorizer.get_feature_names_out()
    coef = _extract_linear_coef(best_pipeline.named_steps["clf"])
    top_fake: List[Dict[str, Any]] = []
    top_real: List[Dict[str, Any]] = []
    if coef is not None:
        top_fake_idx = np.argsort(coef)[::-1][:25]
        top_real_idx = np.argsort(coef)[:25]
        top_fake = [
            {"term": str(feature_names[i]), "weight": round(float(coef[i]), 4)}
            for i in top_fake_idx
        ]
        top_real = [
            {"term": str(feature_names[i]), "weight": round(float(abs(coef[i])), 4)}
            for i in top_real_idx
        ]

    # Persist model + metadata + reports
    model_path = MODELS_DIR / "fake_news_pipeline.joblib"
    joblib.dump(best_pipeline, model_path)
    model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)

    metadata = {
        "best_model_name": best_name,
        "best_model_metrics": best_entry,
        "model_size_mb": model_size_mb,
        "vocabulary_size": int(len(feature_names)),
        "ngram_range": [1, 2],
        "dataset_source": source_name,
        "final_rows": data_summary["final_rows"],
        "train_rows": data_summary["train_rows"],
        "test_rows": data_summary["test_rows"],
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Save concise sample examples from the held-out test set for quick UI demos
    samples = []
    for target_val, label_str in ((0, "REAL"), (1, "FAKE")):
        subset = test_df[test_df["target"] == target_val]
        picked = subset[(subset["word_count"] >= 80) & (subset["word_count"] <= 350)].head(2)
        if len(picked) < 2:
            picked = subset.head(2)
        for _, row in picked.iterrows():
            samples.append(
                {
                    "title": str(row["title"]),
                    "text": str(row["text"])[:1800],
                    "ground_truth": label_str,
                    "source": "Held-out test set",
                }
            )
    (REPORTS_DIR / "sample_articles.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")

    full_report = {
        "best_model_name": best_name,
        "models": model_results,
        "slice_analysis": slice_results,
        "dataset_summary": data_summary,
        "top_fake_features": top_fake,
        "top_real_features": top_real,
        "vocabulary_size": int(len(feature_names)),
        "trained_at": metadata["trained_at"],
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    (REPORTS_DIR / "dataset_summary.json").write_text(json.dumps(data_summary, indent=2), encoding="utf-8")
    (REPORTS_DIR / "top_features.json").write_text(
        json.dumps({"fake": top_fake, "real": top_real}, indent=2), encoding="utf-8"
    )

    # Generate diagnostic plots
    plot_model_comparison(model_results, REPORTS_DIR / "model_comparison.png")
    plot_confusion_matrices(cm_items, REPORTS_DIR / "confusion_matrices.png")
    plot_roc_pr_curves(curve_data, y_test, REPORTS_DIR / "roc_pr_curves.png")
    plot_calibration_curve(curve_data, y_test, REPORTS_DIR / "calibration_curve.png")
    if top_fake and top_real:
        plot_top_features(top_fake, top_real, best_name, REPORTS_DIR / "top_features.png")

    print("\n" + "=" * 68)
    print(f"[train] BEST MODEL: {best_name} | Test F1={best_entry['test_f1']:.4f} | ROC-AUC={best_entry['test_roc_auc']:.4f}")
    print(f"[train] Saved pipeline to {model_path} ({model_size_mb:.2f} MB)")
    print(f"[train] Saved metrics and plots to {REPORTS_DIR}")
    print("=" * 68)
    return full_report


if __name__ == "__main__":
    run_training()
