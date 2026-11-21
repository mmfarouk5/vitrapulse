import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest
from conftest import FixedModel

pytestmark = pytest.mark.integration


def test_installed_console_script(tmp_path: Path) -> None:
    executable = Path(sys.executable).with_name("vitrapulse")
    result = subprocess.run(
        [str(executable), "--version"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == version("vitrapulse")


@pytest.mark.parametrize("batch_size", [0, 1, 2])
def test_fixed_model_batch_contract(fixed_model: FixedModel, batch_size: int) -> None:
    batch = [[[0.0] * 1000 for _ in range(12)] for _ in range(batch_size)]

    logits = fixed_model.predict(batch)

    assert logits == [[-2.0, -1.0, 0.0, 1.0, 2.0, -0.5, 0.5]] * batch_size
