"""Risk bucketing (a UI convention, not a calibrated risk estimate)."""

LOW_BELOW = 0.30


def risk_level(prob: float, threshold: float) -> str:
    """Low < 0.30 <= Medium < decision threshold <= High."""
    if prob >= threshold:
        return "High"
    if prob >= LOW_BELOW:
        return "Medium"
    return "Low"
