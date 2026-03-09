import argparse
import logging
import pickle
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))

from data_loader import DataLoader
from evaluator   import Evaluator
from trainer     import OptunaTrainer
from transformer import fit_transform_split

logger = logging.getLogger(__name__)


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_pipeline(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    setup_logging()

    logger.info("=" * 60)

    # ── 1. Load ───────────────────────────────────────────────────
    loader = DataLoader(
        db_path    = cfg["data"]["db_path"],
        table_name = cfg["data"]["table_name"],
    )
    df = loader.load()

    # ── 2. Transform (clean + engineer + encode, leakage-free) ────
    X_train, X_test, y_train, y_test, transform_pipeline, feature_names = (
        fit_transform_split(df, cfg)
    )

    # ── 3. Train (Optuna Bayesian tuning) ─────────────────────────
    trainer      = OptunaTrainer(cfg)
    model_results = trainer.train_all(X_train, y_train)

    # ── 4. Evaluate ───────────────────────────────────────────────
    evaluator = Evaluator(cfg, feature_names)
    summary   = evaluator.evaluate_all(model_results, X_test, y_test)

    # ── 5. Save best model (full pipeline: transform + classifier) ─
    best_name   = summary.iloc[0]["model"]
    best_result = next(r for r in model_results if r["name"] == best_name)
    model_path  = Path(cfg["output"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "transform_pipeline": transform_pipeline,   # sklearn Pipeline (clean+col_transform)
        "classifier":         best_result["estimator"],
        "feature_names":      feature_names,
        "summary_row":        summary.iloc[0].to_dict(),
        "config":             cfg,
    }
    with open(model_path, "wb") as f:
        pickle.dump(artifact, f)

    logger.info("Best model ('%s') saved to %s", best_name, model_path)
    logger.info("Pipeline completed successfully.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="")
    p.add_argument("--config", default="config.yaml",
                   help="Path to YAML config (default: config.yaml)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(config_path=args.config)
