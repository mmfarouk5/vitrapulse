import json

import numpy as np
import pytest
import torch
from torch import nn

from vitrapulse.devices import prepare_upload
from vitrapulse.explanations import evaluate_explanation, explain
from vitrapulse.signals import LEAD_ORDER, Lead


class WindowModel(nn.Module):
    """MI logit only sees a 200 ms window on II; NORM only sees I."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(12 * 1000, 7, bias=False)
        with torch.no_grad():
            weight = self.linear.weight.view(7, 12, 1000)
            weight.zero_()
            weight[1, 1, 200:220] = 1 / 20
            weight[0, 0, 400:420] = 1 / 20

    def forward(self, signal):
        return self.linear(signal.flatten(1))


def trace(rate):
    times = np.arange(10 * rate) / rate
    signal = 0.1 * np.sin(2 * np.pi * times) + 0.5
    signal[(times >= 2) & (times < 2.2)] += 1
    return prepare_upload(
        tuple(Lead(name, signal.copy(), rate, "mV") for name in reversed(LEAD_ORDER))
    )


@pytest.mark.parametrize("rate", [100, 500])
@pytest.mark.parametrize(("target", "name", "start"), [(1, "II", 200), (0, "I", 400)])
def test_selected_logit_and_overlay_in_acquisition_order(rate, target, name, start):
    model = WindowModel().eval()
    prepared = trace(rate)
    source_copy = [lead.samples.copy() for lead in prepared.original]
    explanation = explain(model, prepared, target)
    assert (
        explanation["target_index"] == target and explanation["reference"] == "zero_mV"
    )
    scale = rate // 100
    for lead, overlay, original in zip(
        prepared.original, explanation["overlay"], source_copy, strict=True
    ):
        assert overlay["name"] == lead.name
        assert overlay["rate_hz"] == rate
        values = np.array(overlay["values"])
        assert values.shape == (rate * 10,)
        np.testing.assert_array_equal(original, lead.samples)
        if lead.name == name:
            np.testing.assert_array_equal(
                np.flatnonzero(values), np.arange(start * scale, (start + 20) * scale)
            )
            logit = model(torch.from_numpy(prepared.model_input_mv[None]))[
                0, target
            ].item()
            assert values[::scale].sum() == pytest.approx(logit, abs=1e-6)
        else:
            assert np.all(values == 0)
    assert all(parameter.grad is None for parameter in model.parameters())


def test_repeatable_matched_windows_references_and_randomized_weights():
    model, prepared = WindowModel().eval(), trace(100)
    result = evaluate_explanation(model, prepared, 1)
    assert result == evaluate_explanation(model, prepared, 1)
    assert result["lead"] == "II" and result["highlighted_start"] == 200
    assert abs(result["highlighted_start"] - result["matched_random_start"]) >= 20
    assert result["highlighted_logit_change"] > 1
    assert result["random_logit_change"] == pytest.approx(0)
    assert result["alternative_reference_cosine"] > 0.9
    assert abs(result["random_weights_cosine"]) < 0.1
    print(json.dumps(result, sort_keys=True, allow_nan=False))
