"""
evaluator.py
------------
Evaluates trained models and writes a comprehensive report including
permutation-based feature importance for the best model.

Permutation importance (over SHAP):
  Permutation importance shuffles each feature column on the test set and
  measures the resulting drop in ROC-AUC. It is model-agnostic, requires
  no additional dependencies, and directly measures *test-set* impact rather
  than training-time statistics. No compilation dependencies — works on any
  platform the pipeline runs on.
"""

import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, auc, classification_report,
    f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score,
)

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluate and compare multiple fitted classifiers."""

    def __init__(self, config: Dict, feature_names: List[str]):
        self.cfg           = config
        self.feature_names = feature_names
        self.results_path  = Path(config["output"]["results_path"])
        self.importance_path = Path(config["output"]["importance_path"])
        self.results_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate_all(
        self,
        model_results: List[Dict],
        X_test: np.ndarray,
        y_test: pd.Series,
    ) -> pd.DataFrame:
        rows = []
        for result in model_results:
            if result.get("estimator") is None:
                continue
            row = self._evaluate_single(result, X_test, y_test)
            rows.append(row)

        summary = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
        self._log_summary(summary)
        self._write_results(summary, model_results, X_test, y_test)
        self._write_feature_importance(model_results[0], X_test, y_test)
        return summary

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _evaluate_single(
        self, result: Dict, X_test: np.ndarray, y_test: pd.Series
    ) -> Dict:
        name = result["name"]
        clf  = result["estimator"]

        y_prob = clf.predict_proba(X_test)[:, 1]
        best_thresh = self._best_f1_threshold(np.array(y_test), y_prob)
        y_pred = (y_prob >= best_thresh).astype(int)

        prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob)
        pr_auc = auc(rec_curve, prec_curve)

        return {
            "model":       name,
            "cv_roc_auc":  result["cv_score"],
            "roc_auc":     round(roc_auc_score(y_test, y_prob), 4),
            "pr_auc":      round(pr_auc, 4),
            "f1":          round(f1_score(y_test, y_pred), 4),
            "precision":   round(precision_score(y_test, y_pred, zero_division=0), 4),
            "recall":      round(recall_score(y_test, y_pred), 4),
            "accuracy":    round(accuracy_score(y_test, y_pred), 4),
            "threshold":   round(best_thresh, 3),
            "best_params": str(result.get("best_params", {})),
        }

    @staticmethod
    def _best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        precs, recs, thresholds = precision_recall_curve(y_true, y_prob)
        f1s = 2 * precs * recs / (precs + recs + 1e-9)
        best_idx = np.argmax(f1s[:-1])
        return float(thresholds[best_idx])

    def _log_summary(self, summary: pd.DataFrame) -> None:
        logger.info(
            "\n%s\n",
            summary[["model", "cv_roc_auc", "roc_auc", "pr_auc", "f1",
                      "precision", "recall"]].to_string(index=False),
        )

    def _write_feature_importance(
        self, best_result: Dict, X_test: np.ndarray, y_test: pd.Series
    ) -> None:
        """
        Compute permutation importance on the test set for the best model.
        Permutation importance = mean drop in ROC-AUC when that feature is shuffled.
        A larger drop = more important feature.
        """
        clf = best_result["estimator"]
        logger.info("Computing permutation importance for '%s'...", best_result["name"])

        perm = permutation_importance(
            clf, X_test, y_test,
            scoring="roc_auc",
            n_repeats=10,
            random_state=self.cfg["data"]["random_state"],
            n_jobs=-1,
        )

        names = self.feature_names if self.feature_names else [
            f"feature_{i}" for i in range(X_test.shape[1])
        ]

        imp_df = pd.DataFrame({
            "feature":    names[:len(perm.importances_mean)],
            "importance": perm.importances_mean,
            "std":        perm.importances_std,
        }).sort_values("importance", ascending=False)

        lines = [
            "=" * 60,
            f"PERMUTATION IMPORTANCE — {best_result['name'].upper()}",
            "(mean drop in ROC-AUC when feature is shuffled)",
            "=" * 60,
            imp_df.to_string(index=False),
        ]
        report = "\n".join(lines)
        logger.info("\n%s", report)
        with open(self.importance_path, "w") as f:
            f.write(report)
        logger.info("Feature importance written to %s", self.importance_path)

    def _write_results(
        self,
        summary: pd.DataFrame,
        model_results: List[Dict],
        X_test: np.ndarray,
        y_test: pd.Series,
    ) -> None:
        lines = []
        lines.append("=" * 70)
        lines.append("")
        lines.append("MODEL COMPARISON")
        lines.append("-" * 70)
        lines.append(
            summary[["model", "cv_roc_auc", "roc_auc", "pr_auc", "f1",
                      "precision", "recall", "accuracy", "threshold"]
            ].to_string(index=False)
        )
        lines.append("")

        best_name   = summary.iloc[0]["model"]
        best_result = next(r for r in model_results if r["name"] == best_name)
        clf         = best_result["estimator"]
        thresh      = summary.iloc[0]["threshold"]
        y_prob      = clf.predict_proba(X_test)[:, 1]
        y_pred      = (y_prob >= thresh).astype(int)

        lines.append(f"BEST MODEL: {best_name.upper()}")
        lines.append(f"Best Hyperparameters: {best_result.get('best_params', {})}")
        lines.append("-" * 70)
        lines.append(classification_report(
            y_test, y_pred, target_names=["No Purchase", "Purchase"]
        ))

        report = "\n".join(lines)
        logger.info(report)
        with open(self.results_path, "w") as f:
            f.write(report)
        logger.info("Results written to %s", self.results_path)
