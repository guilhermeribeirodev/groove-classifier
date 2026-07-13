"""
Generates a synthetic labeled dataset of step patterns for genre
classification training.

Honesty about this approach: real MLOps work usually starts with real,
messy, human-labeled data. We don't have a labeled dataset of real
patterns here, so this generates synthetic examples from genre
conventions (four-to-the-floor techno, syncopated house, boom-bap
hip-hop, breakbeat) with controlled randomness layered on top of each
genre's defining structural rules. This is a legitimate technique
(synthetic data generation IS a real MLOps skill, used heavily when
real labeled data is scarce or expensive) but it's worth being clear
in an interview that this dataset's labels are rule-generated, not
human-annotated — the model is learning the rules we encoded, and its
real-world generalization to actual human-made patterns is untested
until validated against real data.
"""

import random
import json
from typing import Dict, List, Any

STEPS_PER_BAR = 16

GENRES = ["techno", "house", "hiphop", "breakbeat"]


def _steps_from_positions(positions: set, base_velocity: int = 100, vel_jitter: int = 10) -> List[Dict[str, Any]]:
    steps = []
    for i in range(STEPS_PER_BAR):
        if i in positions:
            vel = max(10, min(127, base_velocity + random.randint(-vel_jitter, vel_jitter)))
            steps.append({"on": True, "velocity": vel})
        else:
            steps.append({"on": False, "velocity": 0})
    return steps


def _maybe_drop(positions: set, drop_prob: float) -> set:
    """Randomly drops some hits to introduce realistic pattern variation."""
    return {p for p in positions if random.random() > drop_prob}


def _maybe_add_ghost(positions: set, all_positions: range, add_prob: float, max_add: int = 2) -> set:
    """Randomly adds a small number of extra ghost hits outside the core pattern."""
    candidates = [p for p in all_positions if p not in positions]
    random.shuffle(candidates)
    extra = set()
    for p in candidates[:max_add]:
        if random.random() < add_prob:
            extra.add(p)
    return positions | extra


def generate_techno_pattern() -> Dict[str, Any]:
    """Four-to-the-floor kick, steady off-beat hats, minimal syncopation."""
    kick = _maybe_drop({0, 4, 8, 12}, drop_prob=0.12)
    hat = _maybe_add_ghost({2, 6, 10, 14}, range(16), add_prob=0.35, max_add=3)
    clap = _maybe_drop({4, 12}, drop_prob=0.3) if random.random() > 0.4 else set()
    return {
        "kick": {"steps": _steps_from_positions(kick, base_velocity=110)},
        "hat": {"steps": _steps_from_positions(hat, base_velocity=70, vel_jitter=15)},
        "clap": {"steps": _steps_from_positions(clap, base_velocity=90)},
    }


def generate_house_pattern() -> Dict[str, Any]:
    """Similar four-to-floor kick to techno, but busier off-beat hats and open hats."""
    kick = _maybe_drop({0, 4, 8, 12}, drop_prob=0.12)
    hat = _maybe_add_ghost({2, 6, 10, 14}, range(16), add_prob=0.6, max_add=5)
    clap = _maybe_drop({4, 12}, drop_prob=0.1)
    return {
        "kick": {"steps": _steps_from_positions(kick, base_velocity=105)},
        "hat": {"steps": _steps_from_positions(hat, base_velocity=80, vel_jitter=20)},
        "clap": {"steps": _steps_from_positions(clap, base_velocity=100)},
    }


def generate_hiphop_pattern() -> Dict[str, Any]:
    """Boom-bap: sparser kick with syncopation, snare on 2 and 4 (steps 4, 12)."""
    kick_options = [
        {0, 6, 10},
        {0, 7, 10},
        {0, 3, 10},
        {0, 6, 9, 13},
    ]
    kick = set(random.choice(kick_options))
    kick = _maybe_add_ghost(kick, range(16), add_prob=0.15)
    snare = {4, 12}
    hat = _maybe_drop(set(range(0, 16, 2)), drop_prob=0.15)
    return {
        "kick": {"steps": _steps_from_positions(kick, base_velocity=100)},
        "snare": {"steps": _steps_from_positions(snare, base_velocity=110)},
        "hat": {"steps": _steps_from_positions(hat, base_velocity=60, vel_jitter=20)},
    }


def generate_breakbeat_pattern() -> Dict[str, Any]:
    """Syncopated, chopped-up kick/snare interplay — high syncopation score."""
    kick_options = [
        {0, 3, 6, 10, 13},
        {0, 2, 7, 10, 14},
        {0, 5, 8, 11, 13},
    ]
    kick = set(random.choice(kick_options))
    kick = _maybe_add_ghost(kick, range(16), add_prob=0.2)
    snare_options = [
        {4, 11, 12},
        {4, 9, 12, 15},
    ]
    snare = set(random.choice(snare_options))
    hat = _maybe_drop(set(range(16)), drop_prob=0.3)
    return {
        "kick": {"steps": _steps_from_positions(kick, base_velocity=105)},
        "snare": {"steps": _steps_from_positions(snare, base_velocity=100)},
        "hat": {"steps": _steps_from_positions(hat, base_velocity=55, vel_jitter=25)},
    }


GENERATORS = {
    "techno": generate_techno_pattern,
    "house": generate_house_pattern,
    "hiphop": generate_hiphop_pattern,
    "breakbeat": generate_breakbeat_pattern,
}


def generate_dataset(n_per_class: int = 250, seed: int = 42, label_noise: float = 0.08) -> List[Dict[str, Any]]:
    """
    Returns a list of {pattern, label} dicts, balanced across classes.
    Fixed seed for reproducibility — a real MLOps requirement, not
    optional: reproducible datasets are what make experiment comparisons
    in MLflow meaningful in the first place.

    label_noise: fraction of examples that get a randomly reassigned
    label after generation. Real-world genre labels are never perfectly
    clean — a track someone calls "house" might structurally resemble
    "techno" closely, human annotators disagree, and genre itself is a
    fuzzy category, not a hard rule. Without this, our rule-based
    generators produce artificially perfect class separation that a
    model trivially fits to 100% accuracy — a result that looks great
    but reflects the generator's rigidity, not real-world difficulty.
    This noise floor keeps the benchmark honest.
    """
    random.seed(seed)
    dataset = []
    for genre, generator_fn in GENERATORS.items():
        for _ in range(n_per_class):
            dataset.append({"pattern": generator_fn(), "label": genre})
    random.shuffle(dataset)

    n_noisy = int(len(dataset) * label_noise)
    noisy_indices = random.sample(range(len(dataset)), n_noisy)
    for idx in noisy_indices:
        other_labels = [g for g in GENERATORS if g != dataset[idx]["label"]]
        dataset[idx]["label"] = random.choice(other_labels)

    return dataset


if __name__ == "__main__":
    data = generate_dataset(n_per_class=250)
    with open("dataset.json", "w") as f:
        json.dump(data, f, indent=2)
    print(f"Generated {len(data)} examples across {len(GENERATORS)} genres")
    from collections import Counter
    print("Class balance:", Counter(d["label"] for d in data))
