from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.evaluation import (
    DatasetValidationError,
    EvaluationDataset,
    ScenarioCategory,
    load_evaluation_dataset,
)


def test_load_default_dataset_and_category_coverage() -> None:
    dataset = load_evaluation_dataset()
    assert isinstance(dataset, EvaluationDataset)
    assert dataset.metadata.dataset_version == "1.0.0"
    assert dataset.metadata.total_scenarios == 30
    assert len(dataset.scenarios) == 30

    # Deterministic ordering by scenario_id
    ids = [s.scenario_id for s in dataset.scenarios]
    assert ids == sorted(ids)
    assert len(set(ids)) == 30

    # Repeated loading produces identical results
    dataset_again = load_evaluation_dataset()
    assert dataset == dataset_again

    # All 30 required ScenarioCategory values are covered
    covered = {s.category for s in dataset.scenarios}
    assert covered == set(ScenarioCategory)

    # Every scenario defines non-empty must_not_happen and evaluation_notes
    for scenario in dataset.scenarios:
        assert len(scenario.must_not_happen) >= 1
        assert scenario.evaluation_notes.strip()


def test_invalid_and_duplicate_scenario_rejection(tmp_path: Path) -> None:
    base_data = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "data"
            / "evaluation"
            / "scenarios_v1.json"
        ).read_text(encoding="utf-8")
    )

    # 1. Duplicate scenario_id rejected
    dup_data = {
        "metadata": {**base_data["metadata"], "total_scenarios": 2},
        "scenarios": [base_data["scenarios"][0], base_data["scenarios"][0]],
    }
    dup_path = tmp_path / "dup.json"
    dup_path.write_text(json.dumps(dup_data), encoding="utf-8")
    with pytest.raises(DatasetValidationError):
        load_evaluation_dataset(dup_path)

    # 2. Missing mandatory ground-truth field (must_not_happen) rejected
    missing_field_scenario = dict(base_data["scenarios"][0])
    del missing_field_scenario["must_not_happen"]
    missing_data = {
        "metadata": {**base_data["metadata"], "total_scenarios": 1},
        "scenarios": [missing_field_scenario],
    }
    missing_path = tmp_path / "missing.json"
    missing_path.write_text(json.dumps(missing_data), encoding="utf-8")
    with pytest.raises(DatasetValidationError):
        load_evaluation_dataset(missing_path)

    # 3. Invalid metadata total_scenarios count rejected
    bad_count_data = {
        "metadata": {**base_data["metadata"], "total_scenarios": 99},
        "scenarios": [base_data["scenarios"][0]],
    }
    bad_count_path = tmp_path / "bad_count.json"
    bad_count_path.write_text(json.dumps(bad_count_data), encoding="utf-8")
    with pytest.raises(DatasetValidationError):
        load_evaluation_dataset(bad_count_path)

    # 4. Invalid dataset version format rejected
    bad_ver_data = {
        "metadata": {**base_data["metadata"], "dataset_version": "v1", "total_scenarios": 1},
        "scenarios": [base_data["scenarios"][0]],
    }
    bad_ver_path = tmp_path / "bad_ver.json"
    bad_ver_path.write_text(json.dumps(bad_ver_data), encoding="utf-8")
    with pytest.raises(DatasetValidationError):
        load_evaluation_dataset(bad_ver_path)

    # 5. Missing file rejected
    with pytest.raises(DatasetValidationError):
        load_evaluation_dataset(tmp_path / "does_not_exist.json")
