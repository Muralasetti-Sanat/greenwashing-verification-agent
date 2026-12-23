"""Greenwashing Severity Index (GSI).

GSI = ALPHA * p + BETA * V
  p  classifier probability that the claim is greenwashing
  V  severity weight of the agent's verdict

The weights were fixed before evaluation and were not tuned on the test set.
"""

ALPHA = 0.4
BETA = 0.6

# NOT_TESTABLE sits above OUT_OF_SCOPE on purpose: a claim nobody could ever
# check is a greater concern than one this data happens not to cover.
VERDICT_WEIGHTS = {
    "CONTRADICTED": 1.00,
    "IMPLAUSIBLE": 0.85,
    "NOT_TESTABLE": 0.60,
    "OUT_OF_SCOPE": 0.50,
    "PLAUSIBLE": 0.30,
    "SUPPORTED": 0.00,
}


def gsi(probability, verdict):
    """Return the index, or None if the agent gave no scoreable verdict."""
    weight = VERDICT_WEIGHTS.get(verdict)
    if weight is None:
        return None
    return round(ALPHA * probability + BETA * weight, 3)
