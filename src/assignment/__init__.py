"""Stage-3 calibration and CH-SIA soft-injective assignment."""

from src.assignment.calibration import PlattCalibrator
from src.assignment.chsia import compute_normalized_entropy, solve_chsia, solve_chsia_candidates

__all__ = [
    "PlattCalibrator",
    "compute_normalized_entropy",
    "solve_chsia",
    "solve_chsia_candidates",
]
