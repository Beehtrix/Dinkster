import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform != "linux", reason="Uses the Linux Aimdo native log symbol")
def test_allocator_diagnostics_do_not_reenter_python() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from dinkster_workers.aimdo_bootstrap import bootstrap_aimdo
from comfy_aimdo import control

callbacks = []
control._native_log = lambda level, message: callbacks.append(message)
assert bootstrap_aimdo(True)[0]
control.lib.aimdo_log(3, b"allocator", 1, b"free diagnostic")
assert not callbacks, callbacks
""",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "free diagnostic" in result.stderr
