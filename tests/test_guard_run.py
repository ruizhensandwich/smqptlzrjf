"""tools/guard_run.py: when a run is stopped for leaving the agreed limits."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.guard_run import verdict  # noqa: E402

START = {"epoch": 0, "train_loss": math.nan, "validation_pesq_wb": 3.297, "newnoise_pesq": 3.423}


def row(epoch, alpha=3.0, val=3.30, new=3.43, loss=0.8):
    return {"epoch": epoch, "train_loss": loss, "validation_pesq_wb": val, "newnoise_pesq": new,
            "select_pesq": 3.0, "alpha_db": alpha}


def test_keeps_going_inside_the_limits():
    assert verdict([START]) == ""                       # epoch 0's nan train loss is not a fault
    assert verdict([START, row(1), row(2), row(3)]) == ""


def test_alpha_needs_two_epochs_in_a_row():
    assert verdict([START, row(1, alpha=4.4), row(2, alpha=3.0), row(3, alpha=4.4)]) == ""
    assert verdict([START, row(1), row(2, alpha=4.3), row(3, alpha=4.25)]).startswith("alpha: above")
    assert verdict([START, row(1, alpha=2.5), row(2, alpha=2.4)]).startswith("alpha: below")
    assert verdict([START, row(1, alpha=2.5)]) == ""


def test_baseline_drop_needs_three_epochs_in_a_row():
    low = [row(i, val=3.24) for i in (1, 2, 3)]
    assert verdict([START, *low]).startswith("baseline: validation_pesq_wb")
    assert verdict([START, *low[:2]]) == ""
    assert verdict([START, low[0], row(2), low[2], row(4, val=3.24)]) == ""
    assert "newnoise_pesq" in verdict([START, *[row(i, new=3.37) for i in (1, 2, 3)]])
    assert verdict([START, *[row(i, val=3.26) for i in (1, 2, 3)]]) == ""   # only 0.037 lower


def test_not_finite_stops_at_once():
    assert verdict([START, row(1, loss=math.nan)]).startswith("nan: train_loss")
    assert verdict([START, row(1), row(2, val=math.inf)]).startswith("nan: validation_pesq_wb")


def test_a_stopped_run_takes_its_helper_processes_with_it():
    """6-B: helpers of a stopped trainer kept 17.9 GB of the GPU and the next run died."""
    import os
    import subprocess
    import sys
    import time

    import pytest

    from tools.guard_run import stop_tree

    if os.name != "posix":
        pytest.skip("process groups: POSIX only (the pod)")
    code = ("import subprocess, sys, time;"
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)']);"
            "print(c.pid, flush=True); time.sleep(600)")
    parent = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True,
                              start_new_session=True)
    child = int(parent.stdout.readline())
    stop_tree(parent, grace=5)
    assert parent.poll() is not None
    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        raise AssertionError("the helper process outlived the stopped run")
