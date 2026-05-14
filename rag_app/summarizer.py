from __future__ import annotations

from typing import Any


PART_DISPLAY_NAMES = {
    "NP1PTOT": "Non-motor daily living",
    "NP2PTOT": "Motor daily living",
    "NP3TOT": "Motor examination",
    "NP4TOT": "Motor complications",
}


def build_retrieval_query(prediction: dict[str, Any]) -> str:
    top_parts = sorted(
        prediction["latest_part_totals"].items(),
        key=lambda item: item[1],
        reverse=True,
    )
    top_items = " ".join(field for field, score in prediction["top_items"] if score > 0)
    top_part_terms = " ".join(PART_DISPLAY_NAMES.get(name, name) for name, _ in top_parts[:2])
    return (
        f"Parkinson disease progression UPDRS interpretation {top_part_terms} "
        f"longitudinal assessment PPMI MDS-UPDRS {top_items}"
    ).strip()


def get_severity_band(score: float) -> dict[str, str]:
    if score < 10:
        return {
            "label": "Very mild",
            "description": "low predicted symptom burden at the next visit",
        }
    if score < 25:
        return {
            "label": "Mild",
            "description": "mild predicted symptom burden at the next visit",
        }
    if score < 45:
        return {
            "label": "Moderate",
            "description": "moderate predicted symptom burden at the next visit",
        }
    if score < 65:
        return {
            "label": "High",
            "description": "high predicted symptom burden at the next visit",
        }
    return {
        "label": "Severe",
        "description": "severe predicted symptom burden at the next visit",
    }


def get_trend_message(delta: float) -> tuple[str, str]:
    if delta > 3:
        return "worsening", "The pattern entered on this page looks worse than the earliest visit you entered."
    if delta < -3:
        return "improving", "The pattern entered on this page looks better than the earliest visit you entered."
    return "stable", "The pattern entered on this page looks fairly stable across the visits you entered."


def build_grounding_line(official_hits: list[dict[str, Any]]) -> str:
    support_sentences: list[str] = []
    for hit in official_hits:
        for sentence in hit.get("support_sentences", []):
            cleaned = sentence.strip()
            if cleaned and cleaned not in support_sentences:
                support_sentences.append(cleaned)
    if not support_sentences:
        return ""

    sentence = support_sentences[0].lower()
    topic_map = {
        "gait": "walking and movement",
        "tremor": "tremor symptoms",
        "daily living": "daily activities",
        "motor": "movement-related symptoms",
        "sleep": "sleep-related symptoms",
        "pain": "comfort and pain-related symptoms",
    }
    matched_topics = [label for keyword, label in topic_map.items() if keyword in sentence]
    if matched_topics:
        topic_text = ", ".join(matched_topics[:2])
        return f"Background references used by the app describe Parkinson's impact in areas such as {topic_text}."
    return "Background references used by the app describe Parkinson's impact through changes in symptoms and daily function over time."


def summarize_prediction(
    prediction: dict[str, Any],
    official_hits: list[dict[str, Any]],
    similar_cases: list[dict[str, Any]],
) -> dict[str, Any]:
    predicted_score = prediction["prediction_total_updrs"]
    part_totals = prediction["latest_part_totals"]
    dominant_part = max(part_totals.items(), key=lambda item: item[1])
    severity = get_severity_band(predicted_score)
    trend_label, trend_message = get_trend_message(prediction["trend_delta"])

    case_scores = [case["next_total_updrs"] for case in similar_cases]
    if case_scores:
        neighbor_mean = sum(case_scores) / len(case_scores)
    else:
        neighbor_mean = predicted_score
    dominant_area = PART_DISPLAY_NAMES.get(dominant_part[0], dominant_part[0])
    latest_score = prediction["latest_total_proxy"]
    first_score = prediction["first_total_proxy"]
    grounding_line = build_grounding_line(official_hits)

    summary = (
        f"Based on the information entered, the model expects a {severity['label'].lower()} level of symptoms at the next visit. "
        f"The predicted next-visit score is {predicted_score:.1f}. "
        f"{trend_message} "
        f"Right now, the strongest symptoms on this form appear in {dominant_area.lower()}. "
        f"The overall symptom pattern moved from {first_score:.1f} at the first entered visit to {latest_score:.1f} at the most recent one."
    )
    if grounding_line:
        summary = f"{summary} {grounding_line}"

    patient_notes = [
        f"Predicted next-visit severity: {severity['label']}",
        f"Main area affected right now: {dominant_area}",
        f"Trend across entered visits: {trend_label.capitalize()}",
        "This result is a forecast from the entered scores, not a diagnosis or treatment recommendation.",
    ]

    key_points = [
        f"Predicted next TOTAL_UPDRS: {predicted_score:.1f}",
        f"Predicted severity band: {severity['label']}",
        f"Main area affected: {dominant_area}",
        f"Pattern across visits: {trend_label.capitalize()}",
    ]

    return {
        "summary": summary,
        "key_points": key_points,
        "patient_notes": patient_notes,
        "severity_label": severity["label"],
        "severity_description": severity["description"],
        "trend_label": trend_label.capitalize(),
        "neighbor_mean": neighbor_mean,
    }
