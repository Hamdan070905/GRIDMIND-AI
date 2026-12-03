"""XGBoost model training, persistence, and inference for smart microgrids.
Trains 4 independent XGBRegressor models for: demand, solar, wind, and price.
Provides clean inference interface GridMindForecaster with physical bound enforcement.
"""
import json
import pathlib
import time
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import xgboost as xgb
from .dataset import TARGET_NAMES, build_dataset_for_seeds, TRAIN_SEEDS, VAL_SEEDS

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "forecast"

# Physical domain bounds for microgrid simulation targets
PHYSICAL_BOUNDS = {
    "demand": (0.0, 600.0),       # Base demand 250 kW * bimodal factor (max ~450 kW)
    "solar": (0.0, 300.0),        # solar_peak_kw = 300 kW
    "wind": (0.0, 250.0),         # wind_rated_kw = 250 kW
    "price": (0.01, 1.00),        # TOU tariff ($0.03 - $0.40 range)
}

DEFAULT_HYPERPARAMS = {
    "n_estimators": 150,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "random_state": 42,
    "n_jobs": -1,
    "tree_method": "hist"
}


class GridMindForecaster:
    """Inference engine for microgrid ML forecasts.
    Exposes clean interface: predict_next(features) -> Dict[str, float]
    Enforces physical bounds and returns both raw and bounded predictions.
    """
    def __init__(self, models: Dict[str, xgb.XGBRegressor], feature_columns: List[str], metadata: Optional[Dict] = None):
        self.models = models
        self.feature_columns = feature_columns
        self.metadata = metadata or {}
        self.bounds = PHYSICAL_BOUNDS

    def predict_next(self, features: Union[Dict[str, float], pd.DataFrame, np.ndarray], clip_to_bounds: bool = True) -> Dict[str, float]:
        """Predicts next-hour physical values for demand, solar, wind, and price.
        features: dictionary of feature values or 1-row DataFrame matching self.feature_columns.
        Returns: Dict with keys: demand, solar, wind, price
        """
        if isinstance(features, dict):
            # Convert single dictionary to 1-row DataFrame aligned with feature columns
            row = [features.get(col, 0.0) for col in self.feature_columns]
            X = np.array([row], dtype=np.float32)
        elif isinstance(features, pd.DataFrame):
            X = features[self.feature_columns].to_numpy(dtype=np.float32)
        else:
            X = np.asarray(features, dtype=np.float32)
            if X.ndim == 1:
                X = X.reshape(1, -1)

        preds = {}
        for target in TARGET_NAMES:
            raw_pred = float(self.models[target].predict(X)[0])
            if clip_to_bounds and target in self.bounds:
                low, high = self.bounds[target]
                preds[target] = float(np.clip(raw_pred, low, high))
            else:
                preds[target] = raw_pred
        return preds

    def predict_batch(self, X: pd.DataFrame, clip_to_bounds: bool = True) -> Dict[str, np.ndarray]:
        """Vectorized predictions across multiple rows."""
        X_mat = X[self.feature_columns].to_numpy(dtype=np.float32)
        out = {}
        for target in TARGET_NAMES:
            raw = self.models[target].predict(X_mat)
            if clip_to_bounds and target in self.bounds:
                low, high = self.bounds[target]
                out[target] = np.clip(raw, low, high)
            else:
                out[target] = raw
        return out


def train_forecast_models(train_seeds: List[int] = TRAIN_SEEDS,
                          val_seeds: List[int] = VAL_SEEDS,
                          hyperparams: Optional[Dict] = None,
                          save_dir: Optional[pathlib.Path] = None) -> Tuple[GridMindForecaster, Dict]:
    """Trains 4 independent XGBoost regression models on multi-week chronological series."""
    save_dir = pathlib.Path(save_dir or MODEL_DIR)
    save_dir.mkdir(parents=True, exist_ok=True)
    hp = dict(DEFAULT_HYPERPARAMS)
    if hyperparams:
        hp.update(hyperparams)

    print(f"Generating training data across {len(train_seeds)} seeds ({len(train_seeds)*168} samples)...")
    t0_data = time.time()
    X_train_df, y_train_dict, _ = build_dataset_for_seeds(train_seeds)
    t_data_gen = time.time() - t0_data

    print(f"Generating validation data across {len(val_seeds)} seeds ({len(val_seeds)*168} samples)...")
    X_val_df, y_val_dict, _ = build_dataset_for_seeds(val_seeds)

    # Exclude metadata columns from feature matrix
    meta_cols = ["episode_seed", "step_in_episode"]
    feature_cols = [c for c in X_train_df.columns if c not in meta_cols]

    X_train = X_train_df[feature_cols].to_numpy(dtype=np.float32)
    X_val = X_val_df[feature_cols].to_numpy(dtype=np.float32)

    trained_models = {}
    training_metrics = {}

    print(f"Training 4 XGBoost models with {len(feature_cols)} features...")
    for target in TARGET_NAMES:
        t0_train = time.time()
        y_train = y_train_dict[target].to_numpy(dtype=np.float32)
        y_val = y_val_dict[target].to_numpy(dtype=np.float32)

        reg = xgb.XGBRegressor(**hp)
        reg.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        wall_time = time.time() - t0_train

        val_pred = reg.predict(X_val)
        val_mae = float(np.mean(np.abs(val_pred - y_val)))
        val_rmse = float(np.sqrt(np.mean((val_pred - y_val) ** 2)))

        trained_models[target] = reg
        training_metrics[target] = {
            "training_time_sec": round(wall_time, 2),
            "val_mae": round(val_mae, 4),
            "val_rmse": round(val_rmse, 4),
            "samples_train": len(X_train),
            "samples_val": len(X_val)
        }

        # Save model JSON
        model_file = save_dir / f"xgboost_{target}.json"
        reg.save_model(str(model_file))
        print(f"  [{target}] Trained in {wall_time:.2f}s | Val MAE: {val_mae:.4f} | Val RMSE: {val_rmse:.4f}")

    # Save schema and configuration metadata
    meta = {
        "feature_columns": feature_cols,
        "target_names": TARGET_NAMES,
        "physical_bounds": PHYSICAL_BOUNDS,
        "train_seeds": train_seeds,
        "val_seeds": val_seeds,
        "total_train_samples": len(X_train),
        "total_val_samples": len(X_val),
        "data_gen_time_sec": round(t_data_gen, 2),
        "training_metrics": training_metrics,
        "hyperparameters": hp
    }
    (save_dir / "forecast_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    forecaster = GridMindForecaster(trained_models, feature_cols, meta)
    return forecaster, meta


def load_forecaster(model_dir: Optional[Union[str, pathlib.Path]] = None) -> GridMindForecaster:
    """Loads trained forecaster models and configuration metadata from disk."""
    mdir = pathlib.Path(model_dir or MODEL_DIR)
    config_file = mdir / "forecast_config.json"
    if not config_file.exists():
        raise FileNotFoundError(f"Forecasting config not found at: {config_file}")

    meta = json.loads(config_file.read_text(encoding="utf-8"))
    feature_cols = meta["feature_columns"]
    models = {}
    for target in TARGET_NAMES:
        model_file = mdir / f"xgboost_{target}.json"
        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_file}")
        reg = xgb.XGBRegressor()
        reg.load_model(str(model_file))
        models[target] = reg

    return GridMindForecaster(models, feature_cols, meta)
