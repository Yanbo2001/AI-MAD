"""Calibrate the strength–ductility index and score individual tensile tests."""

import numpy as np

PROPERTIES = ["UTS", "UE"]


def calibrate(measurements, groups, *, stage, features=None, units=None):
    """Calculate the SDI coefficients from tensile measurements and the selected reference groups.

    The caller supplies training measurements for evaluation and all initial
    steel measurements for design. These determine the standard deviations.
    Use each selected worksheet’s UTS and UE pairs to estimate the orientation of its ellipse.
    The legacy features and units keywords are accepted for API compatibility.
    """
    if stage not in ("evaluation", "design"):
        raise ValueError(f"Unknown SDI stage: {stage}")

    scales = measurements[PROPERTIES].to_numpy(float).std(axis=0, ddof=0)
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("UTS and UE must have finite, positive standard deviations")

    directions = []
    group_sizes = {}
    for name, sheet in groups.items():
        pairs = sheet[PROPERTIES].to_numpy(float)
        if len(pairs) < 2 or not np.isfinite(pairs).all():
            raise ValueError(f"Insufficient or invalid SDI measurements in {name}")
        # The Gaussian covariance's minor axis supplies the two divisors
        # in Eq. (1), in vertical then horizontal component order.
        cov = np.cov((pairs / scales).T, ddof=0)
        if cov[0, 1] >= 0:
            raise ValueError(f"Expected a strength–ductility trade-off in {name}")
        _, vectors = np.linalg.eigh(cov)
        directions.append(np.abs(vectors[::-1, 0]))
        group_sizes[name] = len(pairs)
    if not directions:
        raise ValueError("No calibration groups selected")
    a, b = scales * np.mean(directions, axis=0)
    return {
        "stage": stage,
        "a": float(a),
        "b": float(b),
        "orientation_source": "complete_reference_sheets",
        "reference_group_sizes": group_sizes,
        "n_reference_measurements": sum(group_sizes.values()),
        "n_measurements": len(measurements),
    }


def score(measurements, calibration):
    """Compute dimensionless SDI from UTS in MPa and uniform elongation in %."""
    return measurements["UTS"] / calibration["a"] + measurements["UE"] / calibration["b"]
