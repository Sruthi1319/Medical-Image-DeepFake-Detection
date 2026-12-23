
def calculate_integrity(confidence, label):
    """
    Returns a confidence-based indicative score.
    This is NOT a verified image integrity percentage.
    """

    confidence = float(confidence)

    if confidence > 1:
        confidence = confidence / 100

    confidence = max(0.0, min(1.0, confidence))

    label = str(label).strip().lower()

    if label in ["real", "authentic"]:
        score = confidence * 100

    elif label in ["fake", "manipulated"]:
        score = (1 - confidence) * 100

    else:
        raise ValueError("Unknown prediction label.")

    return round(score, 2)


def risk_level(score):

    score = float(score)

    if score >= 80:
        return "LOW"

    elif score >= 50:
        return "MEDIUM"

    return "HIGH"


def confidence_description(confidence):

    confidence = float(confidence)

    if confidence > 1:
        confidence = confidence / 100

    confidence *= 100

    if confidence >= 90:
        return "High model confidence"

    elif confidence >= 70:
        return "Moderate model confidence"

    return "Low model confidence"
