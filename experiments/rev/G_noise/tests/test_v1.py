"""V1 comparison logic."""
import engine as EN

REF = dict(nmse=1e-3, sq_err=1e-4, n_distinct=410, status="ok")


def test_tight():
    t = EN.V1_TIGHT
    assert EN.v1_compare(1e-3 * (1 + 1e-9), 0, 410, REF, t) == "ok"
    assert EN.v1_compare(1e-3 * 1.001, 0, 410, REF, t).startswith("fail")
    assert EN.v1_compare(1e-3, 0, 409, REF, t).startswith("fail:n_distinct")
    assert EN.v1_compare(1e-3, 0, 410, None, t) == "no_reference"
    assert EN.v1_compare(1e-3, 0, 410, dict(REF, status="timeout>300s"), t) == "ref_not_ok"


def test_floor_and_loose():
    t = EN.V1_TIGHT
    r = dict(REF, nmse=1e-28)
    assert EN.v1_compare(3e-27, 0, 410, r, t) == "ok"
    assert EN.v1_compare(1e-15, 0, 410, r, t).startswith("fail")
    lo = EN.V1_LOOSE
    assert EN.v1_compare(1e-3 * 1.001, 0, 410, REF, lo) == "ok"
    assert EN.v1_compare(1e-3 * 1.01, 0, 410, REF, lo).startswith("fail")
    assert EN.v1_compare(1e-14, 0, 410, dict(REF, nmse=1e-13), lo) == "ok"


def test_small_norm_uses_squared_error():
    r = dict(REF, nmse=float("nan"), sq_err=2e-5)
    assert EN.v1_compare(float("nan"), 2e-5, 410, r, EN.V1_TIGHT) == "ok"
    assert EN.v1_compare(float("nan"), 3e-5, 410, r, EN.V1_TIGHT).startswith("fail")
