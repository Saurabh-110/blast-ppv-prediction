"""
recommendation_engine.py
------------------------
Physics-aware, rule-based recommendation engine for blast parameter optimisation.

DGMS (Directorate General of Mines Safety, India) PPV limits:
    < 5   mm/s : Safe
    5-10  mm/s : Caution
    10-25 mm/s : Damage likely
    > 25  mm/s : Highly dangerous

Recommendations follow ISRM guidelines and CMRI field practice.
"""

from dataclasses import dataclass, field
from typing import List
import math


# DGMS limits (mm/s)
DGMS_SAFE       = 5.0
DGMS_CAUTION    = 10.0
DGMS_DAMAGE     = 25.0


@dataclass
class BlastRecommendation:
    risk_level:      str
    compliance:      bool
    recommendations: List[str] = field(default_factory=list)
    priority_action: str = ""
    expected_ppv_after: float = 0.0


def classify_risk(ppv: float) -> str:
    if ppv < DGMS_SAFE:
        return "SAFE"
    elif ppv < DGMS_CAUTION:
        return "CAUTION"
    elif ppv < DGMS_DAMAGE:
        return "DANGER"
    else:
        return "CRITICAL"


def recommend(inputs: dict, ppv: float) -> BlastRecommendation:
    """
    Generate actionable blast parameter recommendations.

    Parameters
    ----------
    inputs : dict with blast parameters
    ppv    : predicted PPV (mm/s)

    Returns
    -------
    BlastRecommendation
    """
    risk     = classify_risk(ppv)
    compliant = ppv < DGMS_SAFE
    recs     = []
    priority = ""
    expected_after = ppv

    Q   = inputs.get("charge_per_delay_kg", 100)
    D   = inputs.get("distance_m", 100)
    b   = inputs.get("burden_m", 3.0)
    s   = inputs.get("spacing_m", 4.0)
    st  = inputs.get("stemming_length_m", 1.5)

    if risk == "SAFE":
        recs.append("Current blast design is within DGMS safe limits (PPV < 5 mm/s).")
        recs.append("Maintain current charge distribution and stemming ratio.")
        priority = "No corrective action required."
        expected_after = ppv

    elif risk == "CAUTION":
        reduction_pct = 15
        new_Q = Q * (1 - reduction_pct / 100)
        new_ppv = ppv * ((new_Q / Q) ** 0.5)
        recs.append(
            f"Reduce charge per delay by {reduction_pct}%: "
            f"{Q:.1f} kg → {new_Q:.1f} kg (estimated PPV: {new_ppv:.2f} mm/s)."
        )
        if st < 1.5 * b:
            recs.append(
                f"Increase stemming to at least {1.5 * b:.1f} m "
                f"(currently {st:.1f} m) to reduce air-blast and surface PPV."
            )
        recs.append("Monitor nearest structure with seismograph during next blast.")
        priority = "Reduce charge per delay by 15%."
        expected_after = new_ppv

    elif risk == "DANGER":
        reduction_pct = 30
        new_Q = Q * (1 - reduction_pct / 100)
        new_ppv_charge = ppv * ((new_Q / Q) ** 0.5)
        dist_increase  = D * 1.25
        new_ppv_dist   = ppv * ((D / dist_increase) ** 1.6)
        recs.append(
            f"Reduce maximum charge per delay by {reduction_pct}%: "
            f"{Q:.1f} kg → {new_Q:.1f} kg (estimated PPV ≈ {new_ppv_charge:.2f} mm/s)."
        )
        recs.append(
            f"Consider increasing blast-to-structure distance to "
            f"{dist_increase:.0f} m (current: {D:.0f} m)."
        )
        recs.append(
            "Switch to electronic detonators for tighter delay control "
            "and reduced vibration stack-up."
        )
        if s / b > 1.5:
            recs.append(
                f"Reduce spacing-to-burden ratio (currently {s/b:.2f}); "
                "target ≤ 1.25 for better energy distribution."
            )
        recs.append("Issue vibration warning to all nearby residents / structures.")
        priority = f"IMMEDIATE: Reduce charge per delay by {reduction_pct}%."
        expected_after = min(new_ppv_charge, new_ppv_dist)

    else:  # CRITICAL
        recs.append(
            "HALT BLAST OPERATION until redesign is approved by a "
            "certified blast engineer."
        )
        new_Q = Q * 0.5
        recs.append(
            f"Proposed emergency charge reduction: {Q:.1f} kg → {new_Q:.1f} kg "
            f"(split into more delays)."
        )
        recs.append(
            "Increase blast-to-structure distance to a minimum of "
            f"{D * 1.5:.0f} m before resuming operations."
        )
        recs.append(
            "Submit Blast Vibration Impact Assessment (BVIA) as required "
            "under DGMS Circular No. 7 of 1997."
        )
        recs.append(
            "Install real-time seismic monitoring for all future blasts."
        )
        priority = "CRITICAL: Stop blast operation immediately."
        expected_after = ppv * 0.55 * ((D / (D * 1.5)) ** 1.6)

    return BlastRecommendation(
        risk_level=risk,
        compliance=compliant,
        recommendations=recs,
        priority_action=priority,
        expected_ppv_after=round(expected_after, 3),
    )


if __name__ == "__main__":
    sample = {
        "charge_per_delay_kg": 180,
        "distance_m": 120,
        "burden_m": 3.0,
        "spacing_m": 4.5,
        "stemming_length_m": 1.2,
    }
    result = recommend(sample, ppv=18.4)
    print(f"Risk: {result.risk_level}")
    print(f"Compliant: {result.compliance}")
    print("Recommendations:")
    for r in result.recommendations:
        print(f"  - {r}")
    print(f"Priority: {result.priority_action}")
    print(f"Expected PPV after: {result.expected_ppv_after} mm/s")
