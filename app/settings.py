"""UI constants: labels, presets, text content, placeholders."""

PAGE_TITLE = "AI4I Predictive Maintenance"
PAGE_ICON = "🛠️"

GREEN = "#2F6B4F"
LIGHT_GREEN = "#7FA88F"
SAND = "#C9B98F"
AMBER = "#C98B2B"
RED = "#A8453A"

DISCLAIMER = (
    "Prototype built on the **synthetic** AI4I 2020 dataset. "
    "It is **not** a validated industrial or safety system."
)

MODE_NAMES = {
    "TWF": "Tool Wear Failure",
    "HDF": "Heat Dissipation Failure",
    "PWF": "Power Failure",
    "OSF": "Overstrain Failure",
    "RNF": "Random Failure",
}

MODE_DESCRIPTIONS = {
    "TWF": "The tool wears out or is replaced after a random point between 200 and 240 min of wear. "
           "Exact timing is stochastic, so this mode is the hardest to pin down.",
    "HDF": "Heat cannot be dissipated: the air/process temperature gap is below about 8.6 K while the "
           "rotational speed is below about 1380 rpm.",
    "PWF": "Power (torque x angular speed) falls below about 3500 W or exceeds about 9000 W.",
    "OSF": "Tool wear x torque exceeds a limit that depends on product type (L 11000, M 12000, H 13000 min*Nm).",
    "RNF": "Random failure with a 0.1% chance, independent of every sensor. It cannot be predicted from the inputs.",
}

MODE_CAVEAT = (
    "These are predicted failure-mechanism indicators, **not** guaranteed causal explanations. "
    "`RNF` is random by design and `TWF` is weak on held-out data (F1 0.08)."
)

PRESETS = {
    "Custom": None,
    "Normal Healthy": dict(Type="M", air=300.0, proc=310.5, rpm=1550, torque=38.0, wear=65),
    "Overheating (HDF)": dict(Type="L", air=303.5, proc=311.5, rpm=1320, torque=48.0, wear=80),
    "High-Power Surge (PWF)": dict(Type="H", air=299.5, proc=309.5, rpm=1650, torque=62.0, wear=50),
    "Heavy Overstrain (OSF)": dict(Type="L", air=300.2, proc=310.4, rpm=1380, torque=58.0, wear=215),
}
DEFAULT_VALUES = PRESETS["Normal Healthy"]

# (min, max, step) for numeric inputs
RANGES = {
    "air": (290.0, 310.0, 0.1),
    "proc": (300.0, 320.0, 0.1),
    "rpm": (500, 4000, 10),
    "torque": (1.0, 100.0, 0.5),
    "wear": (0, 300, 1),
}

PHYSICS_HINTS = {
    "Temp_Diff [K]": "HDF risk if < 8.6 K (with low rpm)",
    "Power [W]": "PWF risk outside 3500-9000 W",
    "Overstrain [min*Nm]": "OSF risk above the tier limit",
    "Overstrain_Ratio": "OSF risk if > 1",
}

# ---- About page: fill in contributions and GitHub URL ----------------------
GITHUB_URL = "https://github.com/yousefkoriem/AI4I-Predictive-Maintenance"
TEAM = [
    {"Name": "Yousef Khaled", "ID": "230399", "Contribution": "<what they did>"},
    {"Name": "Ahmed Maher",   "ID": "230429", "Contribution": "<what they did>"},
    {"Name": "Yousef Rady",   "ID": "230400", "Contribution": "<what they did>"},
    {"Name": "Farah Ahmed",   "ID": "230238", "Contribution": "<what they did>"},
    {"Name": "Hajer Fathi",   "ID": "230423", "Contribution": "<what they did>"},
]
