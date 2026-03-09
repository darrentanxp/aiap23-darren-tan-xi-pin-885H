import logging
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier

logger = logging.getLogger(__name__)

# Optional imports
try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _OPTUNA = True
except ImportError:
    _OPTUNA = False
    logger.warning("optuna not installed — falling back to fixed hyperparameters.")

try:
    from lightgbm import LGBMClassifier
    _LGBM = True
except ImportError:
    _LGBM = False
    logger.warning("lightgbm not installed — LightGBM model will be skipped.")

try:
    from imblearn.over_sampling import SMOTE
    _SMOTE = True
except ImportError:
    _SMOTE = False
    logger.warning("imbalanced-learn not available — MLP will use raw class distribution.")


class OptunaTrainer:
    """
    Train multiple model families using Optuna for hyperparameter search.
    Returns results sorted by cross-validated ROC-AUC.
    """

    def __init__(self, config: Dict):
        self.cfg        = config
        self.tcfg       = config["training"]
        self.rs         = config["data"]["random_state"]
        self.n_trials   = self.tcfg.get("optuna_n_trials", 30)
        self.timeout    = self.tcfg.get("optuna_timeout_seconds", 120)
        self.scoring    = self.tcfg.get("scoring_metric", "roc_auc")
        self.cv         = StratifiedKFold(
            n_splits=self.tcfg["cv_folds"], shuffle=True, random_state=self.rs
        )
        self.results: List[Dict] = []

    def train_all(
        self, X_train: np.ndarray, y_train: np.ndarray
    ) -> List[Dict]:
        builders = {
            "lightgbm":           self._tune_lightgbm,
            "extra_trees":        self._tune_extra_trees,
            "mlp":                self._tune_mlp,
            "logistic_regression": self._tune_logistic_regression,
        }

        for name, builder in builders.items():
            model_cfg = self.tcfg["models"].get(name, {})
            if not model_cfg.get("enabled", False):
                logger.info("Skipping '%s' (disabled).", name)
                continue

            logger.info("Tuning '%s' with Optuna (%d trials)...", name, self.n_trials)
            t0 = time.time()
            result = builder(model_cfg["search_space"], X_train, y_train)
            if result is None:
                continue
            result["name"]       = name
            result["train_time"] = round(time.time() - t0, 2)
            self.results.append(result)
            logger.info(
                "  %-25s CV %s=%.4f  (%.1fs)",
                name, self.scoring, result["cv_score"], result["train_time"],
            )

        self.results.sort(key=lambda r: r["cv_score"], reverse=True)
        return self.results

    def _tune_lightgbm(self, space: Dict, X: np.ndarray, y: np.ndarray) -> Optional[Dict]:
        if not _LGBM:
            return None

        neg, pos = (y == 0).sum(), (y == 1).sum()

        def objective(trial):
            params = {
                "n_estimators":      trial.suggest_int("n_estimators", *space["n_estimators"]),
                "learning_rate":     trial.suggest_float("learning_rate", *space["learning_rate"], log=True),
                "max_depth":         trial.suggest_int("max_depth", *space["max_depth"]),
                "num_leaves":        trial.suggest_int("num_leaves", *space["num_leaves"]),
                "subsample":         trial.suggest_float("subsample", *space["subsample"]),
                "colsample_bytree":  trial.suggest_float("colsample_bytree", *space["colsample_bytree"]),
                "min_child_samples": trial.suggest_int("min_child_samples", *space["min_child_samples"]),
            }
            model = LGBMClassifier(
                **params,
                scale_pos_weight=neg / pos,
                random_state=self.rs,
                n_jobs=-1,
                verbose=-1,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scores = cross_val_score(model, X, y, cv=self.cv, scoring=self.scoring, n_jobs=-1)
            return scores.mean()

        best_params, estimator = self._run_optuna(objective, space, X, y,
            lambda p: LGBMClassifier(
                **p,
                scale_pos_weight=neg / pos,
                random_state=self.rs, n_jobs=-1, verbose=-1,
            )
        )
        return {"estimator": estimator, "cv_score": self._cv_score(estimator, X, y), "best_params": best_params}

    def _tune_extra_trees(self, space: Dict, X: np.ndarray, y: np.ndarray) -> Dict:
        feature_options = space.get("max_features", ["sqrt", "log2"])

        def objective(trial):
            params = {
                "n_estimators":     trial.suggest_int("n_estimators", *space["n_estimators"]),
                "max_depth":        trial.suggest_int("max_depth", *space["max_depth"]),
                "min_samples_split": trial.suggest_int("min_samples_split", *space["min_samples_split"]),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", *space["min_samples_leaf"]),
                "max_features":     trial.suggest_categorical("max_features", feature_options),
            }
            model = ExtraTreesClassifier(**params, class_weight="balanced",
                                         random_state=self.rs, n_jobs=-1)
            scores = cross_val_score(model, X, y, cv=self.cv, scoring=self.scoring, n_jobs=-1)
            return scores.mean()

        best_params, estimator = self._run_optuna(objective, space, X, y,
            lambda p: ExtraTreesClassifier(**p, class_weight="balanced",
                                           random_state=self.rs, n_jobs=-1)
        )
        return {"estimator": estimator, "cv_score": self._cv_score(estimator, X, y), "best_params": best_params}

    def _tune_mlp(self, space: Dict, X: np.ndarray, y: np.ndarray) -> Dict:
        # Handle class imbalance for MLP via SMOTE if available
        X_fit, y_fit = self._apply_smote(X, y)

        # Map string config to actual layer tuples
        layer_map = {
            "64": (64,), "128": (128,),
            "64_32": (64, 32), "128_64": (128, 64), "256_128": (256, 128),
        }

        def objective(trial):
            layer_key = trial.suggest_categorical("hidden_layer_sizes", space["hidden_layer_sizes"])
            params = {
                "hidden_layer_sizes": layer_map[layer_key],
                "alpha":              trial.suggest_float("alpha", *space["alpha"], log=True),
                "learning_rate_init": trial.suggest_float("learning_rate_init",
                                                          *space["learning_rate_init"], log=True),
                "max_iter":           space["max_iter"][0],
            }
            model = MLPClassifier(**params, early_stopping=True,
                                  random_state=self.rs, activation="relu")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scores = cross_val_score(model, X_fit, y_fit, cv=self.cv,
                                         scoring=self.scoring, n_jobs=1)
            return scores.mean()

        def mlp_factory(p):
            # p["hidden_layer_sizes"] may still be the string key — remap before constructing
            resolved = {**p, "hidden_layer_sizes": layer_map.get(p["hidden_layer_sizes"], p["hidden_layer_sizes"])}
            return MLPClassifier(**resolved, early_stopping=False,
                                 random_state=self.rs, activation="relu")

        best_params, estimator = self._run_optuna(objective, space, X_fit, y_fit, mlp_factory)
        # Store the resolved tuple in best_params for reporting
        best_params["hidden_layer_sizes"] = layer_map.get(
            best_params["hidden_layer_sizes"], best_params["hidden_layer_sizes"]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimator.fit(X_fit, y_fit)
        cv_score = self._cv_score(estimator, X_fit, y_fit)
        return {"estimator": estimator, "cv_score": cv_score, "best_params": best_params}

    def _tune_logistic_regression(self, space: Dict, X: np.ndarray, y: np.ndarray) -> Dict:
        def objective(trial):
            solver = trial.suggest_categorical("solver", space["solver"])
            params = {
                "C":       trial.suggest_float("C", *space["C"], log=True),
                "solver":  solver,
                "max_iter": space["max_iter"][0],
            }
            model = LogisticRegression(**params, class_weight="balanced",
                                       random_state=self.rs)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scores = cross_val_score(model, X, y, cv=self.cv, scoring=self.scoring, n_jobs=-1)
            return scores.mean()

        best_params, estimator = self._run_optuna(objective, space, X, y,
            lambda p: LogisticRegression(**p, class_weight="balanced", random_state=self.rs)
        )
        return {"estimator": estimator, "cv_score": self._cv_score(estimator, X, y), "best_params": best_params}

    def _run_optuna(
        self, objective, space: Dict, X: np.ndarray, y: np.ndarray,
        model_factory
    ) -> Tuple[Dict, Any]:
        """Run an Optuna study and return (best_params, fitted_estimator)."""
        if _OPTUNA:
            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=self.rs),
            )
            study.optimize(
                objective,
                n_trials=self.n_trials,
                timeout=self.timeout,
                show_progress_bar=False,
            )
            best_params = study.best_params
        else:
            # Fallback: use first value in each range
            best_params = {k: v[0] if isinstance(v, list) else v for k, v in space.items()}

        estimator = model_factory(best_params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimator.fit(X, y)
        return best_params, estimator

    def _cv_score(self, estimator: Any, X: np.ndarray, y: np.ndarray) -> float:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_val_score(estimator, X, y, cv=self.cv,
                                     scoring=self.scoring, n_jobs=-1)
        return round(scores.mean(), 4)

    def _apply_smote(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        strategy = self.tcfg.get("imbalance_strategy", "class_weight")
        if strategy == "smote" and _SMOTE:
            logger.info("Applying SMOTE for MLP training.")
            sm = SMOTE(random_state=self.rs)
            return sm.fit_resample(X, y)
        return X, y