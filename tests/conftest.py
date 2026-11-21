"""Shared test doubles for the model boundary."""

import pytest


class FixedModel:
    """Return the same seven synthetic logits for each recording."""

    def predict(self, batch: list[list[list[float]]]) -> list[list[float]]:
        return [[-2.0, -1.0, 0.0, 1.0, 2.0, -0.5, 0.5] for _ in batch]


@pytest.fixture
def fixed_model() -> FixedModel:
    """Provide deterministic inference without weights, patients or services."""
    return FixedModel()
