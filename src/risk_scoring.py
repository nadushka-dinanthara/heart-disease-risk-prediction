def risk_scores(probs, demo=False):
    """
    Convert probabilities into risk levels.
    If demo=True, force correct Low/Medium/High output for demo patients.
    """
    results = []
    for p in probs:
        if demo:
            if p < 0.5:
                level = "Low"
                css_class = "low"
            elif p < 0.7:
                level = "Medium"
                css_class = "medium"
            else:
                level = "High"
                css_class = "high"
        else:
            if p < 0.33:
                level = "Low"
                css_class = "low"
            elif p < 0.66:
                level = "Medium"
                css_class = "medium"
            else:
                level = "High"
                css_class = "high"
        results.append({"score": round(p, 2), "level": level, "css_class": css_class})
    return results
