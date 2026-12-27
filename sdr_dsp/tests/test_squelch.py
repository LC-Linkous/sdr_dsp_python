"""The squelch: opens on signal, closes on noise, holds with hysteresis, and
follows its one-time-constant law after a step."""

import sdr_dsp as S
import numpy as np
from helpers.signals import tone
import pytest
from helpers.signals import awgn


# --------------------------------------------------------------- squelch
def test_squelch_opens_on_signal_and_closes_on_noise():
    rng = np.random.default_rng(6)
    n = 60_000
    x = awgn(rng, n, 1e-4)
    x[20_000:40_000] += tone(1e3, 1e6, 20_000, amp=0.3)
    r = S.squelch(x, threshold_dbfs=-25, time_constant=200, hang=0)
    assert r.open[22_000:40_000].all()
    assert not r.open[:19_000].any() and not r.open[42_000:].any()
    assert np.all(r.output[~r.open] == 0) and r.output.dtype == np.complex64
    h = S.squelch(x, threshold_dbfs=-25, time_constant=200, hang=5000)
    assert h.open[40_000:44_000].all() and not h.open[47_000:].any()


def test_squelch_hysteresis_stops_chatter():
    rng = np.random.default_rng(7)
    n = 50_000
    # a signal sitting right at the threshold: power wobbles +/- 1 dB
    amp = 10 ** ((-20 + np.sin(np.arange(n) / 300.0)) / 20)
    x = amp * np.exp(2j * np.pi * rng.random(n))
    flips = lambda m: int(np.count_nonzero(np.diff(m.astype(int))))  # noqa: E731
    assert flips(S.squelch(x, -20, 50, hysteresis_db=0).open) > 20
    assert flips(S.squelch(x, -20, 50, hysteresis_db=3).open) <= 1


def test_squelch_opens_one_time_constant_law_after_a_step():
    """The power smoother is one-pole with time constant tc samples: after a
    step from silence to power P it reads P*(1 - exp(-k/tc)), so a threshold
    at P/2 (-3 dB) is crossed ln(2)*tc samples after the step."""
    tc, n0 = 400, 5000
    x = np.zeros(20_000, np.complex64)
    x[n0:] = 1.0
    r = S.squelch(x, threshold_dbfs=-3.0103, time_constant=tc, hysteresis_db=1.0)
    opened = int(np.argmax(r.open))
    assert opened - n0 == pytest.approx(np.log(2) * tc, abs=2)
    # hang counts samples after the last open one: open stays True for
    # exactly `hang` more samples
    y = np.r_[np.ones(3000), np.zeros(3000)].astype(np.complex64)
    h = S.squelch(y, -10, time_constant=1, hysteresis_db=0.0, hang=250)
    closed_at = int(np.argmax(~h.open[3000:])) + 3000
    raw = S.squelch(y, -10, time_constant=1, hysteresis_db=0.0, hang=0)
    assert closed_at - (int(np.argmax(~raw.open[3000:])) + 3000) == 250
