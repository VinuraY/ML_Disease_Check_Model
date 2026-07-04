"""
Deterministic rule-based lookup table keyed to the predicted class(es),
populated from the optimal parameter ranges.
"""

REMEDIATION_RULES = {
    "Nitrogen Deficiency": {
        "action": "Check/raise N ppm toward 100-150 ppm range.",
        "sensor_checks": ["Verify EC within 1.2-1.8 mS/cm."]
    },
    "Phosphorus Deficiency": {
        "action": "Increase P levels (target 30-50 ppm).",
        "sensor_checks": ["Check root health and water temperature (optimal 18-22°C, low temp inhibits P uptake)."]
    },
    "Potassium Deficiency": {
        "action": "Increase K levels (target 150-200 ppm).",
        "sensor_checks": ["Verify EC within 1.2-1.8 mS/cm."]
    },
    "Calcium Deficiency": {
        "action": "Check Ca levels (target 150-200 ppm). Improve transpiration.",
        "sensor_checks": ["Check relative humidity is within 50-70%.", "Ensure adequate airflow over leaves."]
    },
    "Magnesium Deficiency": {
        "action": "Increase Mg levels (target 40-60 ppm).",
        "sensor_checks": ["Check pH is within 5.5-6.0 to ensure Mg availability."]
    },
    "Downy Mildew": {
        "action": "Apply appropriate fungicide, reduce humidity, increase air circulation.",
        "sensor_checks": ["Verify relative humidity < 70%.", "Ensure no condensation on leaves."]
    },
    "Bacterial Leaf Spot": {
        "action": "Remove infected leaves. Apply copper-based bactericide if severe.",
        "sensor_checks": ["Avoid overhead watering/splashing.", "Check humidity and reduce if needed."]
    },
    "Bottom Rot": {
        "action": "Remove infected lower leaves. Ensure plant base is not waterlogged.",
        "sensor_checks": ["Check growing medium moisture levels."]
    },
    "Gray Mold / Botrytis": {
        "action": "Remove infected tissue immediately to prevent spread. Increase ventilation.",
        "sensor_checks": ["Lower humidity.", "Ensure water temperature 18-22°C."]
    },
    "Powdery Mildew": {
        "action": "Increase air circulation, apply sulfur or potassium bicarbonate.",
        "sensor_checks": ["Verify relative humidity.", "Check temperature fluctuations."]
    },
    "Lettuce Mosaic Virus": {
        "action": "Cull infected plants immediately. Control aphid vectors.",
        "sensor_checks": ["Inspect for pests."]
    },
    "Tipburn": {
        "action": "Increase airflow. Ca cannot reach new leaf tissue due to low transpiration.",
        "sensor_checks": ["Check relative humidity is within 50-70%.", "Check for excessive EC."]
    },
    "Bolting Stress": {
        "action": "Harvest immediately if marketable, or cull. Shade plants if heat-stressed.",
        "sensor_checks": ["Check ambient temperature (likely too high).", "Check water temperature."]
    },
    "Healthy": {
        "action": "No action needed.",
        "sensor_checks": ["Maintain current optimal parameters (pH 5.5-6.0, EC 1.2-1.8 mS/cm, water temp 18-22°C)."]
    }
}

def get_remediation(condition_name):
    """
    Returns the deterministic remediation advice for a given condition.
    """
    return REMEDIATION_RULES.get(condition_name, {
        "action": "No specific remediation defined.",
        "sensor_checks": []
    })
