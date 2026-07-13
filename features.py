"""
Feature extraction for groove/genre classification.

Input: a step pattern in the same JSON shape our step sequencer exports —
a dict of track_name -> list of {on, velocity} step objects, 16 steps
per bar (matching STEPS_PER_BAR in the sequencer's HTML/JS).

The features here are hand-engineered rather than learned end-to-end
(e.g. via a neural net on raw steps) deliberately: for a small synthetic
dataset, hand-engineered features from real musical knowledge (density,
syncopation, which steps land on-beat vs off-beat) generalize far better
than trying to learn structure from a few hundred examples. This is a
real, defensible tradeoff to discuss in an interview — "I used domain
knowledge to hand-craft features because the dataset was too small for
a model to learn useful structure from raw steps alone" is a legitimate
engineering decision, not a shortcut.
"""

from typing import Dict, List, Any
import numpy as np

STEPS_PER_BAR = 16
CANONICAL_TRACKS = ["kick", "snare", "hat", "clap", "perc"]


def _track_steps(pattern: Dict[str, Any], track_name: str) -> List[float]:
    """
    Returns a 16-length velocity array (0.0-1.0) for a track, or all
    zeros if that track isn't present in this pattern. Missing tracks
    are common and legitimate (e.g. a pattern with no clap) — not an
    error case.
    """
    track = pattern.get(track_name)
    if not track:
        return [0.0] * STEPS_PER_BAR
    steps = track.get("steps", [])
    result = []
    for i in range(STEPS_PER_BAR):
        if i < len(steps) and steps[i].get("on"):
            result.append(steps[i].get("velocity", 100) / 127.0)
        else:
            result.append(0.0)
    return result


def _density(velocities: List[float]) -> float:
    """Fraction of steps that are active — a basic busy-ness measure."""
    active = sum(1 for v in velocities if v > 0)
    return active / STEPS_PER_BAR


def _onbeat_ratio(velocities: List[float]) -> float:
    """
    Fraction of this track's active hits that land on the 4 quarter-note
    beats (steps 0, 4, 8, 12) versus off-beat positions. A four-to-the-
    floor kick scores high here; a syncopated/dubby pattern scores low.
    """
    onbeat_positions = {0, 4, 8, 12}
    active = [i for i, v in enumerate(velocities) if v > 0]
    if not active:
        return 0.0
    onbeat = sum(1 for i in active if i in onbeat_positions)
    return onbeat / len(active)


def _syncopation(velocities: List[float]) -> float:
    """
    Fraction of active hits landing on the 'and' 16th positions
    (odd-indexed steps) — a proxy for syncopation/swing feel, directly
    relevant to the Perlon/Villalobos-style patterns from other sessions.
    """
    active = [i for i, v in enumerate(velocities) if v > 0]
    if not active:
        return 0.0
    offbeat16 = sum(1 for i in active if i % 2 == 1)
    return offbeat16 / len(active)


def _mean_velocity(velocities: List[float]) -> float:
    active = [v for v in velocities if v > 0]
    return float(np.mean(active)) if active else 0.0


def _velocity_variance(velocities: List[float]) -> float:
    """High variance = more human/dynamic hits; near-zero = machine-flat."""
    active = [v for v in velocities if v > 0]
    return float(np.var(active)) if len(active) > 1 else 0.0


def extract_features(pattern: Dict[str, Any]) -> np.ndarray:
    """
    Builds a fixed-length feature vector from a multi-track step pattern.
    Order matters and must stay consistent between training and inference —
    this is exactly the kind of train/serve skew bug that trips up real
    MLOps pipelines, so feature order is defined once, here, and reused
    by both train.py and the API's inference path rather than duplicated.
    """
    features = []
    for track_name in CANONICAL_TRACKS:
        vel = _track_steps(pattern, track_name)
        features.extend([
            _density(vel),
            _onbeat_ratio(vel),
            _syncopation(vel),
            _mean_velocity(vel),
            _velocity_variance(vel),
        ])
    return np.array(features, dtype=np.float32)


def feature_names() -> List[str]:
    """Human-readable names matching extract_features' output order —
    used for logging, debugging, and MLflow feature importance display."""
    names = []
    for track_name in CANONICAL_TRACKS:
        names.extend([
            f"{track_name}_density",
            f"{track_name}_onbeat_ratio",
            f"{track_name}_syncopation",
            f"{track_name}_mean_velocity",
            f"{track_name}_velocity_variance",
        ])
    return names
