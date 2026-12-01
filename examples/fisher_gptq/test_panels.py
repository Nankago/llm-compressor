"""Guard the candidate-at-a-time scoring mode used by the four-billion model."""

import json

import pytest
from merge_panels import merge


def write_panel(tmp_path, name, positions=3):
    path = tmp_path / f"{name}.json"
    path.write_text(
        json.dumps(
            {
                "builds": {name: {"arm": name}},
                "quality": {"bf16": {"kl": 0}, name: {"kl": 0.125}},
                "evaluation_s": {"bf16": 1, name: 2},
                "positions": positions,
                "test": {"sha256": "same"},
                "pairs": {},
            }
        )
    )
    return path


def test_merge_keeps_candidate_scores_and_counts_each_teacher_pass(tmp_path):
    result = merge([write_panel(tmp_path, "A"), write_panel(tmp_path, "B")])
    assert result["builds"] == {"A": {"arm": "A"}, "B": {"arm": "B"}}
    assert result["evaluation_s"] == {"bf16": 2, "A": 2, "B": 2}
    assert result["quality"] == {
        "bf16": {"kl": 0},
        "A": {"kl": 0.125},
        "B": {"kl": 0.125},
    }


def test_merge_rejects_changed_position_count_or_duplicate_candidate(tmp_path):
    first = write_panel(tmp_path, "A")
    for other in (write_panel(tmp_path, "B", positions=4), first):
        with pytest.raises(ValueError, match="Inconsistent"):
            merge([first, other])
