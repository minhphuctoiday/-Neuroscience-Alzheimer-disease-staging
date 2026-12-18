"""Test-access guard: no dataset over TEST patients can be built (or read) unless a stage explicitly opens the test
set (final evaluation, heatmaps, leakage audit). Training, model selection and threshold choice therefore cannot touch
test images by accident: they would raise LeakageError.

A dataset records whether the test set was open when it was BUILT, so DataLoader worker processes (which do not share
this module's state) keep the guarantee.
"""
from contextlib import contextmanager

from pipeline.constants import TEST

_state = {"test_open": 0, "reason": None}


class LeakageError(RuntimeError):
    pass


@contextmanager
def open_test(reason: str):
    _state["test_open"] += 1
    previous, _state["reason"] = _state["reason"], reason
    try:
        yield
    finally:
        _state["test_open"] -= 1
        _state["reason"] = previous


def test_is_open() -> bool:
    return _state["test_open"] > 0


def check_split_access(split: str) -> None:
    if split == TEST and not test_is_open():
        raise LeakageError("the TEST split was requested outside open_test(...): only the final evaluation, "
                           "the heatmap export and the leakage audit may read test patients")
