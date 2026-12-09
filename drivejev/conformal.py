"""Conformal prediction set and the one-level slow-down rule of the driving module.

Split conformal prediction turns the option probabilities into a set of options that may be
correct. On calibration decisions with expert labels y_i, the non-conformity score is
e_i = 1 - p_{i, y_i}; q_hat is its ceil((n + 1)(1 - alpha)) / n quantile and tau = 1 - q_hat.
At decision time the set is C = {k : p_k >= tau}, together with the most likely option.

When the set holds more than one option, the vehicle is not changing lanes, its speed is at
least v_min and the most likely option accelerates or keeps the speed, the rule keeps the
direction and lowers the speed command by one level (accelerate to keep, keep to decelerate),
provided that the lowered option is also in the set. Uncertainty becomes a slower speed and never
a stop.
"""
from __future__ import annotations

import math

LANE_CHANGE = {"CHANGE_LANE_LEFT", "CHANGE_LANE_RIGHT"}
ONE_LEVEL_DOWN = {"ACCELERATE": "KEEP", "KEEP": "DECELERATE"}
V_MIN = 3.1


def calibrate(expert_probabilities, alpha=0.1):
    """q_hat from the probabilities the model gave to the expert's option on calibration decisions."""
    scores = sorted(1.0 - float(p) for p in expert_probabilities)
    n = len(scores)
    rank = min(n, math.ceil((n + 1) * (1 - alpha)))
    return scores[rank - 1]


def prediction_set(option_ids, probabilities, q_hat):
    """Options whose probability is at least tau = 1 - q_hat, plus the most likely option."""
    best = option_ids[max(range(len(probabilities)), key=probabilities.__getitem__)]
    chosen = [o for o, p in zip(option_ids, probabilities) if 1.0 - p <= q_hat]
    if best not in chosen:
        chosen.append(best)
    return chosen


def slow_down(option_ids, probabilities, q_hat, speed_mps, executing=None, v_min=V_MIN):
    """The meta-action to execute and whether the rule lowered the speed.

    executing: the meta-action the vehicle is currently executing ("DIRECTION+SPEED"), or None."""
    best = option_ids[max(range(len(probabilities)), key=probabilities.__getitem__)]
    conformal = prediction_set(option_ids, probabilities, q_hat)
    direction, speed = best.split("+")
    fast_enough = speed_mps is not None and math.isfinite(float(speed_mps)) and float(speed_mps) >= v_min
    not_changing_lane = direction not in LANE_CHANGE and (executing is None or executing.split("+")[0] not in LANE_CHANGE)
    if len(conformal) > 1 and fast_enough and not_changing_lane and speed in ONE_LEVEL_DOWN:
        lowered = f"{direction}+{ONE_LEVEL_DOWN[speed]}"
        if lowered in conformal:
            return lowered, True
    return best, False
