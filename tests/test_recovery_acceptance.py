"""Synthetic, local registry restore and rollback acceptance; no production claim."""

import shutil

import pytest
from test_configurable import write_config

from localdesk.pipeline import run_experiment
from localdesk.registry import Registry


def test_restored_snapshot_preserves_active_version_and_predictions(tmp_path):
    experiment = write_config(tmp_path, gates={"min_accuracy": 0.0})
    run_experiment(experiment, run_id="stable")
    registry = Registry(experiment.registry)
    registry.promote("stable")
    expected = registry.load_active()[0].predict("red request topic0")
    backup = tmp_path / "backup"
    shutil.copytree(experiment.registry, backup)
    run_experiment(experiment, run_id="candidate")
    registry.promote("candidate")
    restored = Registry(backup)
    backend, manifest = restored.load_active()
    assert manifest["run_id"] == "stable"
    assert backend.predict("red request topic0") == expected
    registry.promote("stable")
    assert registry.load_active()[1]["run_id"] == "stable"


def test_restored_snapshot_rejects_corrupted_model(tmp_path):
    experiment = write_config(tmp_path, gates={"min_accuracy": 0.0})
    run_experiment(experiment, run_id="stable")
    Registry(experiment.registry).promote("stable")
    restored = tmp_path / "restore"
    shutil.copytree(experiment.registry, restored)
    (restored / "stable" / "model.json.gz").write_bytes(b"corrupt backup")
    with pytest.raises(ValueError, match="checksum"):
        Registry(restored).load_active()


@pytest.mark.parametrize("value", [float("inf"), float("nan"), -0.1, 1.1, True])
def test_quality_gates_reject_invalid_probability_metrics(value):
    from localdesk.registry import assess_quality

    report = {
        "classification": {"accuracy": value, "macro_f1": 0.9, "ece": 0.1},
        "accepted_accuracy": 0.9,
        "coverage": 0.8,
    }
    assert not assess_quality(report, {"min_accuracy": 0.0})["qualified"]


@pytest.mark.parametrize(
    ("gate", "metric"),
    [
        ("min_accuracy", "accuracy"),
        ("min_macro_f1", "macro_f1"),
        ("max_ece", "ece"),
        ("min_accepted_accuracy", "accepted_accuracy"),
        ("min_coverage", "coverage"),
    ],
)
@pytest.mark.parametrize(
    ("value", "minimum_passes", "maximum_passes"),
    [
        (0, False, True),
        (0.5, True, True),
        (1, True, False),
        (True, False, False),
        (False, False, False),
        (None, False, False),
        ("0.9", False, False),
        (-0.1, False, False),
        (1.1, False, False),
        (float("nan"), False, False),
        (float("inf"), False, False),
        (float("-inf"), False, False),
        (10**400, False, False),
    ],
)
def test_quality_boundaries(gate, metric, value, minimum_passes, maximum_passes):
    from localdesk.registry import assess_quality

    report = {
        "classification": {"accuracy": 0.8, "macro_f1": 0.8, "ece": 0.1},
        "accepted_accuracy": 0.8,
        "coverage": 0.8,
    }
    target = report if metric in report else report["classification"]
    target[metric] = value
    result = assess_quality(report, {gate: 0.5})
    expected = maximum_passes if gate == "max_ece" else minimum_passes
    assert result["gates"][gate]["passed"] is expected
    assert result["qualified"] is expected


def test_oversized_integer_threshold_is_a_configuration_error():
    from localdesk.config import number

    with pytest.raises(ValueError):
        number(10**400, "min_accuracy")
