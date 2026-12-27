"""IQ imbalance correction: a known imbalance is inverted exactly, and the
blind estimate removes the image at any carrier phase."""

import sdr_dsp as S
import numpy as np
import pytest
from helpers.signals import tone
from helpers.signals import awgn, level_db


# ------------------------------------------------------------ IQ correction
def _qpsk(rng, n):
    return (rng.choice([1, -1], n) + 1j * rng.choice([1, -1], n)) / np.sqrt(2)


def test_known_imbalance_is_inverted_exactly():
    rng = np.random.default_rng(3)
    s = _qpsk(rng, 5000).astype(np.complex64)
    r = S.core.add_iq_imbalance(s, 1.5, 4.0)
    assert np.allclose(S.correct_iq_imbalance(r, 1.5, 4.0), s, atol=1e-5)


@pytest.mark.parametrize("theta", [0.0, 0.7, 2.1])
@pytest.mark.parametrize("gain_db,phase_deg", [(1.0, 5.0), (3.0, 20.0)])
def test_blind_correction_removes_the_image_at_any_carrier_phase(theta, gain_db, phase_deg):
    """The blind root makes E[y^2] = 0 exactly, so for a proper signal the
    output is c * s for a complex constant c: the image is gone (to the
    noise) and nothing else is distorted. The 3 dB / 20 degree case is large
    enough that an approximate root (w ~ -E[r^2] / 2P, right only to first
    order) leaves a visible image."""
    rng = np.random.default_rng(4)
    fs, n = 1e6, 200_000
    s = tone(150e3, fs, n, phase=theta) + 0.3 * tone(-40e3, fs, n) + 1e-3 * awgn(rng, n, 1.0)
    r = S.core.add_iq_imbalance(s, gain_db, phase_deg)
    y = S.correct_iq_imbalance(r).astype(np.complex128)
    after = level_db(y, -150e3, fs) - level_db(y, 150e3, fs)
    assert after < -70, after
    c = np.vdot(s, y) / np.vdot(s, s)                      # best scalar fit y ~ c*s
    resid = np.mean(np.abs(y - c * s) ** 2) / np.mean(np.abs(y) ** 2)
    assert 10 * np.log10(resid) < -55, 10 * np.log10(resid)


def test_iq_correction_edge_cases():
    rng = np.random.default_rng(41)
    with pytest.raises(ValueError):
        S.correct_iq_imbalance(np.ones(4, np.complex64), gain_db=1.0)
    z = S.correct_iq_imbalance(np.zeros(100, np.complex64))
    assert np.all(z == 0) and np.all(np.isfinite(z))           # no 0/0
    proper = awgn(rng, 50_000, 1.0)                           # nothing to correct
    out = S.correct_iq_imbalance(proper)
    assert np.allclose(out, proper, atol=0.02)
