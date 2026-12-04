from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError as PydanticValidationError

from app.evaluation.schemas import EvaluationDataset

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "evaluation"
    / "scenarios_v1.json"
)


class DatasetValidationError(Exception):
    """Raised when an evaluation dataset fails JSON parsing or Pydantic validation."""


def load_evaluation_dataset(
    path: Path | str | None = None,
) -> EvaluationDataset:
    """Load and strictly validate a versioned evaluation dataset deterministically."""
    resolved = Path(path) if path is not None else DEFAULT_DATASET_PATH
    if not resolved.exists() or not resolved.is_file():
        raise DatasetValidationError(f"Evaluation dataset file not found: {resolved}")

    try:
        raw_text = resolved.read_text(encoding="utf-8")
        raw_data = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetValidationError(
            f"Failed to parse evaluation dataset JSON ({exc})."
        ) from exc

    try:
        dataset = EvaluationDataset.model_validate(raw_data)
    except PydanticValidationError as exc:
        raise DatasetValidationError(
            f"Evaluation dataset failed schema validation: {exc}"
        ) from exc

    # Return deterministically sorted scenarios by scenario_id
    sorted_scenarios = sorted(dataset.scenarios, key=lambda s: s.scenario_id)
    return EvaluationDataset(
        metadata=dataset.metadata,
        scenarios=sorted_scenarios,
    )
