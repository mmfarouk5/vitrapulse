"""Optional acceptance check for T04 on all native PTB-XL 1.0.3 pairs."""

import os
from collections import Counter

import numpy as np
import pytest

from vitrapulse.ptbxl import read_metadata
from vitrapulse.signals import LEAD_ORDER
from vitrapulse.waveforms import prepare_ptbxl_record


def test_full_native_release() -> None:
    root = os.getenv("VITRAPULSE_PTBXL_ROOT")
    if not root:
        pytest.skip("set VITRAPULSE_PTBXL_ROOT to run the full waveform check")
    metadata = read_metadata(root)
    assert len(metadata.records) == 21799
    decisions = Counter()
    reasons = Counter()
    scored_with_notes = 0
    for record in metadata.records.values():
        result = prepare_ptbxl_record(root, record)
        decisions[result.decision] += 1
        reasons.update(flag.reason for flag in result.flags)
        original = {lead.name.upper(): lead for lead in result.original}
        constant = []
        assert len(original) == len(LEAD_ORDER)
        for index, name in enumerate(LEAD_ORDER):
            lead = original[name.upper()]
            assert lead.unit == "mV" and lead.rate_hz == 100 and lead.skew_samples == 0
            assert lead.samples.shape == (1000,) and np.isfinite(lead.samples).all()
            if np.all(lead.samples == lead.samples[0]):
                constant.append(name)
            if result.model_input_mv is not None:
                assert np.array_equal(
                    result.model_input_mv[index], lead.samples.astype(np.float32)
                )
        if constant:
            assert result.model_input_mv is None
            assert any(
                flag.reason == "constant_lead" and set(flag.leads) == set(constant)
                for flag in result.flags
            )
        else:
            assert (
                result.model_input_mv is not None
                and result.model_input_mv.shape == (12, 1000)
            )
            assert np.isfinite(result.model_input_mv).all()
            scored_with_notes += bool(result.flags)
    print(
        f"Decisions {dict(decisions)}, scored with notes {scored_with_notes}, ECGs by flag {dict(reasons)}"
    )
