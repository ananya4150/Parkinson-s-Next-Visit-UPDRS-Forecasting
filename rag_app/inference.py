from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import torch

from rag_app.config import FEATURE_STATS_PATH, MODEL_PATH, TARGET_STATS_PATH
from rag_app.features import build_model_input
from transformer_model import TimeSeriesTransformer


@dataclass(frozen=True)
class ModelAssets:
    feature_names: list[str]
    feature_mean: np.ndarray
    feature_std: np.ndarray
    scale_mask: np.ndarray
    target_mean: float
    target_std: float
    model: TimeSeriesTransformer
    device: torch.device


@lru_cache(maxsize=1)
def load_model_assets() -> ModelAssets:
    feature_stats = np.load(FEATURE_STATS_PATH, allow_pickle=True)
    target_stats = np.load(TARGET_STATS_PATH)

    feature_names = feature_stats["feature_names"].tolist()
    feature_mean = feature_stats["mean"].astype(np.float32)
    feature_std = feature_stats["std"].astype(np.float32)
    scale_mask = feature_stats["scale_mask"].astype(bool)

    target_mean = float(target_stats["mean"][0])
    target_std = float(target_stats["std"][0])

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = TimeSeriesTransformer(num_vars=len(feature_names)).to(device)
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    return ModelAssets(
        feature_names=feature_names,
        feature_mean=feature_mean,
        feature_std=feature_std,
        scale_mask=scale_mask,
        target_mean=target_mean,
        target_std=target_std,
        model=model,
        device=device,
    )


def predict_next_total_updrs(visits: list[dict[str, Any]], enroll_age: float, sex: float) -> dict[str, Any]:
    assets = load_model_assets()
    scaled_matrix, mask, metadata = build_model_input(
        visits=visits,
        enroll_age=enroll_age,
        sex=sex,
        feature_names=assets.feature_names,
        feature_mean=assets.feature_mean,
        feature_std=assets.feature_std,
        scale_mask=assets.scale_mask,
    )

    with torch.no_grad():
        model_input = torch.tensor(scaled_matrix, dtype=torch.float32).unsqueeze(0).to(assets.device)
        model_mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0).to(assets.device)
        pred_scaled = assets.model(model_input, model_mask).cpu().numpy().reshape(-1)[0]

    pred_original = pred_scaled * assets.target_std + assets.target_mean
    metadata["prediction_scaled"] = float(pred_scaled)
    metadata["prediction_total_updrs"] = float(pred_original)
    metadata["scaled_matrix"] = scaled_matrix
    metadata["input_mask"] = mask
    return metadata
