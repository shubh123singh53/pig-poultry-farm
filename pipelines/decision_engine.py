"""
decision_engine.py
==================
Rule-based engine that converts PPE violations + ML risk scores
into concrete biosecurity actions and SOP recommendations.
"""

from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime


# ── Action definitions ─────────────────────────────────────────────────────────

@dataclass
class Action:
    code:        str
    title:       str
    description: str
    severity:    str          # "critical" | "warning" | "info"
    icon:        str = "⚠"
    triggered_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


ACTIONS_CATALOGUE = {
    # PPE-violation triggered
    "no_gloves_isolation": Action(
        code="no_gloves_isolation",
        title="Isolate Worker – No Gloves",
        description=(
            "Worker detected without gloves in biosecure zone. "
            "Escort to decontamination room. Do not allow re-entry without full PPE."
        ),
        severity="critical",
        icon="🛑",
    ),
    "no_mask_isolation": Action(
        code="no_mask_isolation",
        title="Isolate Worker – No Mask",
        description=(
            "Worker detected without respiratory protection. "
            "Immediately isolate from flock. Sanitize exposed area."
        ),
        severity="critical",
        icon="🛑",
    ),
    "no_vest_warning": Action(
        code="no_vest_warning",
        title="PPE Reminder – Missing Vest",
        description=(
            "High-visibility vest not detected. Issue replacement vest from supply station. "
            "Log non-compliance event."
        ),
        severity="warning",
        icon="⚠️",
    ),
    "no_helmet_warning": Action(
        code="no_helmet_warning",
        title="PPE Reminder – Missing Hard Hat",
        description=(
            "Hard hat not detected. Worker must collect PPE before re-entering zone."
        ),
        severity="warning",
        icon="⚠️",
    ),
    # Sensor-risk triggered
    "high_risk_quarantine": Action(
        code="high_risk_quarantine",
        title="QUARANTINE – High Outbreak Risk",
        description=(
            "ML model predicts HIGH outbreak risk based on environmental readings. "
            "Quarantine affected pen. Contact veterinarian immediately. "
            "Suspend all non-essential personnel entry."
        ),
        severity="critical",
        icon="🚨",
    ),
    "high_ammonia_ventilation": Action(
        code="high_ammonia_ventilation",
        title="Increase Ventilation – High Ammonia",
        description=(
            "Ammonia levels exceed 25 ppm. Activate emergency ventilation fans. "
            "Check litter moisture and remove wet bedding. Monitor flock behavior."
        ),
        severity="critical",
        icon="💨",
    ),
    "high_temp_action": Action(
        code="high_temp_action",
        title="Heat Stress Protocol",
        description=(
            "Temperature above 32 °C. Activate cooling misters, increase fan speed. "
            "Provide electrolytes in water. Check mortality rates every 30 minutes."
        ),
        severity="critical",
        icon="🌡️",
    ),
    "high_humidity_action": Action(
        code="high_humidity_action",
        title="Humidity Control Required",
        description=(
            "Humidity above 80%. Increase ventilation rate. "
            "Check water nipple leaks. Consider litter amendment application."
        ),
        severity="warning",
        icon="💧",
    ),
    "medium_risk_monitor": Action(
        code="medium_risk_monitor",
        title="Heightened Monitoring Mode",
        description=(
            "Moderate risk level detected. Increase observation frequency to every 15 minutes. "
            "Prepare isolation pen. Notify farm manager."
        ),
        severity="warning",
        icon="👁️",
    ),
    "sanitization_required": Action(
        code="sanitization_required",
        title="Sanitization Protocol",
        description=(
            "Multiple PPE violations detected in zone. "
            "Perform full sanitization of walkways and contact surfaces. "
            "Log and report to biosecurity officer."
        ),
        severity="warning",
        icon="🧴",
    ),
    "contact_vet": Action(
        code="contact_vet",
        title="Contact Veterinarian",
        description=(
            "Combination of environmental risk + PPE violations. "
            "Contact on-call veterinarian. Document all readings and violations for report."
        ),
        severity="critical",
        icon="🩺",
    ),
    "low_risk_ok": Action(
        code="low_risk_ok",
        title="All Systems Normal",
        description=(
            "PPE compliance satisfactory. Environmental parameters within safe range. "
            "Continue standard monitoring protocol."
        ),
        severity="info",
        icon="✅",
    ),
}


# ── Decision engine ────────────────────────────────────────────────────────────

@dataclass
class DecisionResult:
    actions:      list[Action]
    overall_risk: str         # "Low" | "Medium" | "High"
    summary:      str
    sop_steps:    list[str]


def evaluate(
    ppe_violations: list[str],   # e.g. ["no_gloves", "no_mask"]
    sensor_reading: dict,        # from sensor_pipeline.get_live_sensor_reading()
    ml_risk: str,                # "Low" | "Medium" | "High"
) -> DecisionResult:
    """
    Core rule engine. Takes PPE violations + sensor data + ML prediction
    and returns a DecisionResult with prioritised actions.
    """
    actions: list[Action] = []

    violations = [v.lower().replace(" ", "_") for v in ppe_violations]

    # ── PPE violation rules ────────────────────────────────────────────────────
    if "no_gloves" in violations or "no_safety_vest_gloves" in violations:
        actions.append(ACTIONS_CATALOGUE["no_gloves_isolation"])
    if "no_mask" in violations or "no_safety_vest_mask" in violations:
        actions.append(ACTIONS_CATALOGUE["no_mask_isolation"])
    if "no_safety_vest" in violations or "no_vest" in violations:
        actions.append(ACTIONS_CATALOGUE["no_vest_warning"])
    if "no_hard_hat" in violations or "no_helmet" in violations:
        actions.append(ACTIONS_CATALOGUE["no_helmet_warning"])
    if len(violations) >= 2:
        actions.append(ACTIONS_CATALOGUE["sanitization_required"])

    # ── Sensor threshold rules ─────────────────────────────────────────────────
    temp    = sensor_reading.get("temperature", 25)
    humid   = sensor_reading.get("humidity", 60)
    ammonia = sensor_reading.get("ammonia_ppm", 5)

    if ammonia > 25:
        actions.append(ACTIONS_CATALOGUE["high_ammonia_ventilation"])
    if temp > 32:
        actions.append(ACTIONS_CATALOGUE["high_temp_action"])
    if humid > 80:
        actions.append(ACTIONS_CATALOGUE["high_humidity_action"])

    # ── ML risk rules ──────────────────────────────────────────────────────────
    if ml_risk == "High":
        actions.append(ACTIONS_CATALOGUE["high_risk_quarantine"])
        if violations:
            actions.append(ACTIONS_CATALOGUE["contact_vet"])
    elif ml_risk == "Medium":
        actions.append(ACTIONS_CATALOGUE["medium_risk_monitor"])

    # ── Fallback ───────────────────────────────────────────────────────────────
    if not actions:
        actions.append(ACTIONS_CATALOGUE["low_risk_ok"])

    # ── Deduplicate ────────────────────────────────────────────────────────────
    seen = set()
    unique_actions = []
    for a in actions:
        if a.code not in seen:
            seen.add(a.code)
            unique_actions.append(a)

    # ── Determine overall risk ─────────────────────────────────────────────────
    severities = [a.severity for a in unique_actions]
    if "critical" in severities:
        overall = "High"
    elif "warning" in severities:
        overall = "Medium"
    else:
        overall = "Low"

    # ── Summary string ─────────────────────────────────────────────────────────
    crit_count = severities.count("critical")
    warn_count = severities.count("warning")
    if crit_count:
        summary = f"⚠ {crit_count} CRITICAL action(s) required. Immediate response needed."
    elif warn_count:
        summary = f"⚡ {warn_count} warning(s). Monitor closely and take corrective action."
    else:
        summary = "✅ Farm conditions normal. Maintain standard procedures."

    # ── SOP steps ──────────────────────────────────────────────────────────────
    sop_steps = _build_sop(unique_actions, ml_risk, sensor_reading)

    return DecisionResult(
        actions      = unique_actions,
        overall_risk = overall,
        summary      = summary,
        sop_steps    = sop_steps,
    )


def _build_sop(actions: list[Action], ml_risk: str, sensor: dict) -> list[str]:
    steps = []
    has_critical = any(a.severity == "critical" for a in actions)

    if has_critical:
        steps.append("1. STOP all non-essential movement in the affected zone immediately.")
        steps.append("2. Alert farm manager and biosecurity officer via radio/phone.")

    if any(a.code in ("no_gloves_isolation","no_mask_isolation") for a in actions):
        steps.append("3. Escort non-compliant worker(s) to decontamination station.")
        steps.append("4. Issue replacement PPE from supply cabinet (Zone B, Shelf 3).")

    if any(a.code == "sanitization_required" for a in actions):
        steps.append("5. Spray 0.5% hypochlorite solution on all contact surfaces.")
        steps.append("6. Log sanitization event in the Biosecurity Register (Form BS-04).")

    if sensor.get("ammonia_ppm", 0) > 25:
        steps.append("7. Set ventilation fans to MAX (switch panel: VAC-01 → VAC-06).")
        steps.append("8. Remove wet litter from affected pen within 2 hours.")

    if sensor.get("temperature", 0) > 32:
        steps.append("9. Activate cooling misters (Pump Room A, switch CM-3).")
        steps.append("10. Add electrolyte supplement to drinking water at 1 g/L.")

    if ml_risk == "High":
        steps.append("11. Isolate affected pen. Lock access gate. Post 'QUARANTINE' sign.")
        steps.append("12. Call veterinarian: Dr. Mehta +91-98XX-XXXX. Report within 30 min.")
        steps.append("13. Complete Incident Report Form IR-01 and submit to farm director.")

    if not steps:
        steps = [
            "✓ Continue standard 30-minute observation rounds.",
            "✓ Verify PPE compliance at zone entry checkpoints.",
            "✓ Log environmental readings every hour.",
        ]

    return steps
