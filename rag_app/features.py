from __future__ import annotations

from datetime import date, datetime
from typing import Any

import numpy as np

from rag_app.config import MAX_SEQ_LEN, PART_ITEM_GROUPS, PART_TOTAL_FIELDS


def parse_visit_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return datetime.fromisoformat(value).date()
    raise ValueError(f"Unsupported visit date value: {value!r}")


def coerce_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        return float(stripped)
    return float(value)


def compute_part_totals(filled_fields: dict[str, float]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for part_name, item_fields in PART_ITEM_GROUPS.items():
        total_name = PART_TOTAL_FIELDS[part_name]
        totals[total_name] = float(sum(filled_fields.get(field, 0.0) for field in item_fields))
    return totals


def build_model_input(
    visits: list[dict[str, Any]],
    enroll_age: float,
    sex: float,
    feature_names: list[str],
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    scale_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if not visits:
        raise ValueError("At least one visit is required.")

    sorted_visits = sorted(visits, key=lambda visit: parse_visit_date(visit["visit_date"]))

    dynamic_fields = [field for fields in PART_ITEM_GROUPS.values() for field in fields]
    raw_rows: list[dict[str, float]] = []
    visit_dates = [parse_visit_date(visit["visit_date"]) for visit in sorted_visits]
    first_date = visit_dates[0]

    previous_filled = {field: 0.0 for field in dynamic_fields}
    recent_burden_history: list[float] = []
    recent_part_totals: list[dict[str, float]] = []
    recent_item_scores: list[dict[str, float]] = []

    for index, visit in enumerate(sorted_visits):
        raw_values = {
            field: coerce_optional_float(visit.get(field))
            for field in dynamic_fields
        }

        filled_values: dict[str, float] = {}
        missing_flags: dict[str, float] = {}
        for field in dynamic_fields:
            raw_value = raw_values[field]
            missing_flags[f"{field}_missing"] = 1.0 if raw_value is None else 0.0
            filled_values[field] = previous_filled[field] if raw_value is None else raw_value
            previous_filled[field] = filled_values[field]

        totals = compute_part_totals(filled_values)
        for part_name, total_field in PART_TOTAL_FIELDS.items():
            all_blank = all(raw_values[item] is None for item in PART_ITEM_GROUPS[part_name])
            missing_flags[f"{total_field}_missing"] = 1.0 if all_blank else 0.0

        months_since_first = round((visit_dates[index] - first_date).days / 30.44, 4)
        if index == 0:
            months_since_prev = 0.0
        else:
            months_since_prev = round((visit_dates[index] - visit_dates[index - 1]).days / 30.44, 4)

        feature_row = {
            **filled_values,
            **totals,
            **missing_flags,
            "ENROLL_AGE": float(enroll_age),
            "SEX": float(sex),
            "months_since_first": float(months_since_first),
            "months_since_prev": float(months_since_prev),
        }
        raw_rows.append(feature_row)
        recent_part_totals.append(totals)
        recent_item_scores.append(filled_values)
        recent_burden_history.append(sum(totals.values()))

    feature_matrix = np.zeros((MAX_SEQ_LEN, len(feature_names)), dtype=np.float32)
    mask = np.zeros(MAX_SEQ_LEN, dtype=np.float32)

    rows_to_keep = raw_rows[-MAX_SEQ_LEN:]
    effective_len = len(rows_to_keep)
    start_idx = MAX_SEQ_LEN - effective_len

    for offset, row in enumerate(rows_to_keep):
        feature_matrix[start_idx + offset] = np.array(
            [float(row.get(feature_name, 0.0)) for feature_name in feature_names],
            dtype=np.float32,
        )

    mask[start_idx:] = 1.0

    scaled_matrix = feature_matrix.copy()
    scaled_matrix[:, scale_mask] = (
        scaled_matrix[:, scale_mask] - feature_mean[scale_mask]
    ) / feature_std[scale_mask]

    latest_part_totals = recent_part_totals[-1]
    latest_total_proxy = float(sum(latest_part_totals.values()))
    first_total_proxy = float(recent_burden_history[0])

    latest_items = recent_item_scores[-1]
    top_items = sorted(latest_items.items(), key=lambda item: item[1], reverse=True)[:6]

    metadata = {
        "visit_count": len(sorted_visits),
        "visit_dates": [visit.isoformat() for visit in visit_dates],
        "latest_part_totals": latest_part_totals,
        "total_proxy_trend": recent_burden_history,
        "latest_total_proxy": latest_total_proxy,
        "first_total_proxy": first_total_proxy,
        "trend_delta": latest_total_proxy - first_total_proxy,
        "top_items": top_items,
    }

    return scaled_matrix, mask, metadata
