"""tools/collect_dev_data.py: the gain-ladder verdict and the corpus plan.

The verdict once flagged a legitimately weak capture (5 counts against a
3-count target) as UNEXPECTEDLY STRONG, because a ratio tolerance is wrong
down where the ~2-count quantization floor dominates. The other two fixes from
that first corpus run are tested with their own code: the below-band quiet
search in test_preflight.py, the warning de-duplication in test_probe.py.
"""


from helpers.scripts import load_script


# ---------------------------------------------------------------------------
# 1. verdict tolerance at low counts
# ---------------------------------------------------------------------------
dev = load_script("tools/collect_dev_data.py")


def _health(ok, counts):
    return {"ok": ok, "adc_counts": counts, "channel_excess_db": 20.0,
            "reasons": []}


def test_weak_capture_at_quantization_floor_is_ok():
    """The exact case from the run: target 3.0, measured 5.0, health still
    'ok' because a strong station can't be turned down far enough. Must NOT
    be flagged."""
    v = dev.judge_capture("weak", _health(True, 5.0), at_min_gain=False,
                          target_counts=3.0)
    assert v.startswith("ok"), v


def test_weak_capture_genuinely_too_strong_is_flagged():
    """Well above the absolute floor and not at min gain -> still caught."""
    v = dev.judge_capture("weak", _health(True, 40.0), at_min_gain=False,
                          target_counts=3.0)
    assert "UNEXPECTEDLY STRONG" in v


def test_weak_capture_below_health_is_always_ok():
    v = dev.judge_capture("weak", _health(False, 5.0), at_min_gain=False,
                          target_counts=3.0)
    assert v.startswith("ok (intentionally weak)")


def test_weak_tolerance_uses_ratio_when_target_is_large():
    """For a comfortable target the 2.5x ratio governs, not the +3 floor."""
    assert dev.judge_capture("weak", _health(True, 45.0), False,
                             target_counts=20.0).startswith("ok")   # <= 50
    assert "UNEXPECTEDLY" in dev.judge_capture(
        "weak", _health(True, 60.0), False, target_counts=20.0)     # > 50


def test_empty_verdicts_unchanged():
    assert dev.judge_capture("empty", _health(False, 2.0), False).startswith(
        "ok (intentionally empty)")
    assert "HAS SIGNAL" in dev.judge_capture("empty", _health(True, 30.0),
                                             at_min_gain=False)
    assert dev.judge_capture("empty", _health(True, 30.0),
                             at_min_gain=True).startswith("ok")


def test_signal_verdicts_unchanged():
    assert dev.judge_capture("signal", _health(True, 70.0), False) == "ok"
    assert dev.judge_capture("signal", _health(False, 70.0), False) == \
        "UNEXPECTEDLY EMPTY"


# --- collect_dev_data plan ----------------------------------------------
def test_every_setup_change_is_undone_by_the_same_capture():
    """A capture that asks for a physical change (antenna off) must ask for
    it to be undone right after itself; otherwise the next capture in the
    plan is silently recorded in the changed state."""
    for n, ds in dev.build_plan().items():
        for cap in ds["captures"]:
            if cap.get("prompt"):
                assert cap.get("restore_prompt"), (
                    f"data_{n}/{cap['name']} changes the setup but never "
                    f"restores it")


def test_rate_ladder_ratios_are_stated_correctly():
    from fractions import Fraction
    for cap in dev.build_plan()[3]["captures"]:
        want = Fraction(48_000, int(cap["rate"]))
        assert cap["purpose"].endswith(f"{want.numerator}/{want.denominator}")
