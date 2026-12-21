"""Live-only controls. Change data in-place without recapturing the solver graphs."""

import math

from gnm_live.layout import DYNAMIC, EXPRESSION, EXPRESSIONS, HEAD_ROTATION
from gnm_live.tracking.regions import REGIONS

# Absolute weights in the GNM v4.0 live objective, before normalization by
# residual count. Calibration has its own identity and expression priors.
CONTROLS = {
    "confidence": (0.5, 1),
    "smoothing": (0.9, 0.95),
    "smooth_other": (0.3, 0.95),
    "velocity": (50_000, 400_000),
    "acceleration": (50_000, 400_000),
    "orientation": (10, 80),
    "eye_orientation": (0.1, 0.8),
    "translation": (10_000, 80_000),
    "expression": (0.05, 2),
    "pose": (0.1, 2),
    "identity": (1, 5),
    "joint_expression": (1, 5),
    "lips": (0.001, 0.008),
    "eye_contact": (100_000, 800_000),
    "eye_collision": (100_000, 800_000),
    "teeth": (100_000_000, 800_000_000),
    "tongue": (100_000, 800_000),
    "inner": (100_000, 800_000),
}
DEFAULTS = {name: limits[0] for name, limits in CONTROLS.items()}
CONTACT = {
    "sticky_lips": "lips",
    "eyeball_contact": "eye_contact",
    "eyeball_intersection": "eye_collision",
    "upper_teeth_intersection": "teeth",
    "lower_teeth_intersection": "teeth",
    "tongue_tip_intersection": "tongue",
    "tongue_middle_intersection": "tongue",
    "tongue_back_intersection": "tongue",
}


def validated(values):
    if not isinstance(values, dict) or set(values) != set(CONTROLS):
        raise ValueError("A full set of tracking parameters is required")
    for key, value in values.items():
        if type(value) not in (int, float) or not 0 <= value <= CONTROLS[key][1]:
            raise ValueError(f"Parameter out of range: {key}")
    return dict(values)


class Tuning:
    def __init__(self, objective):
        self.objective = objective
        self.reference = objective.precision.clone()
        self.diagonal = self.reference.new_zeros(DYNAMIC)
        self.factors = self.reference.new_empty(len(CONTROLS))
        self.values = None
        self.apply(DEFAULTS)

    def apply(self, values):
        values = validated(values)
        if self.values == values:
            return
        self.filtering = any(values[key] > 0 for key in REGIONS)
        self.objective.precision.copy_(self.reference * values["identity"])
        # Neck/head and eyes have different temporal penalties.
        self.objective.head.rotation_weights[:2] = values["orientation"]
        self.objective.head.rotation_weights[2:] = values["eye_orientation"]
        self.diagonal[EXPRESSION] = values["expression"] / EXPRESSIONS
        self.diagonal[HEAD_ROTATION] = values["pose"] / 3
        # Contact kernels already include sqrt(model weight / count). Fold the
        # correction into both r and J, keeping the captured graph and default
        # rounding unchanged. Ordered writes happen on the solver stream.
        factors = dict(values)
        for name, key in CONTACT.items():
            weight = self.objective.head.loss_weights[name]
            factors[key] = math.sqrt(values[key] / weight)
        factors["inner"] = math.sqrt(
            values["inner"] / self.objective.head.loss_weights["tongue_tip_intersection"]
        )
        self.factors.copy_(self.reference.new_tensor([factors[k] for k in CONTROLS]))
        self.values = values

    def __getitem__(self, key):
        return self.factors[tuple(CONTROLS).index(key)]

    def contact(self, name, inner=False):
        return self["inner" if inner else CONTACT[name]]
