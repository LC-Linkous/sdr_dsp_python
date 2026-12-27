"""Tests for fingerprinting feature extraction.

The organizing principle (matching the library's verify-against-truth rule): the
forward model in ``channel_impairments`` is the oracle for the estimators in
``features``. Apply a known impairment; confirm recovery within tolerance.
"""

from __future__ import annotations

import numpy as np
import pytest

from sdr_dsp.core.channel_impairments import (
    add_iq_imbalance,
    add_pa_nonlinearity,
    add_phase_noise,
    make_device_impairments,
    apply_device_impairments,
)
from sdr_dsp.core.features import (
    estimate_iq_imbalance,
    iq_image_ratio,
    estimate_cfo_ppm,
    estimate_phase_noise_variance,
    decide_symbols,
    error_vector,
    evm_stats,
    fingerprint_vector,
    FEATURE_NAMES,
    EVM_FEATURE_NAMES,
)
from sdr_dsp import core as C


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def proper_signal():
    """A proper (E[s^2]~=0) complex signal.

    Built from an exactly-balanced QPSK alphabet (each of the 4 points used an
    equal number of times, then shuffled) so the pseudo-covariance E[s^2] is
    zero by construction rather than approximately-zero by luck. This isolates
    the estimator under test from the finite-sample E[s^2] floor; a separate
    consideration (documented in estimate_iq_imbalance) is that real signals do
    carry that floor.
    """
    rng = np.random.default_rng(0)
    const = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]) / np.sqrt(2)
    reps = 5000
    syms = np.tile(const, reps)          # exactly balanced: sum(s^2) == 0
    rng.shuffle(syms)
    return syms.astype(np.complex64)


# ---------------------------------------------------------------------------
# forward-model invariants (F0)
# ---------------------------------------------------------------------------
def test_iq_imbalance_zero_is_identity(proper_signal):
    out = add_iq_imbalance(proper_signal, 0.0, 0.0)
    assert np.allclose(out, proper_signal, atol=1e-5)


def test_pa_linear_is_identity(proper_signal):
    out = add_pa_nonlinearity(proper_signal, [1.0])
    assert np.allclose(out, proper_signal, atol=1e-5)


def test_phase_noise_zero_linewidth_is_identity(proper_signal):
    out = add_phase_noise(proper_signal, 1e6, 0.0)
    assert np.allclose(out, proper_signal)


def test_imbalance_increases_image_power(proper_signal):
    """More imbalance -> more pseudo-covariance (image) power."""
    p_small = np.abs(np.mean(add_iq_imbalance(proper_signal, 0.2, 1.0) ** 2))
    p_large = np.abs(np.mean(add_iq_imbalance(proper_signal, 1.0, 5.0) ** 2))
    assert p_large > p_small


def test_device_is_deterministic():
    d1 = make_device_impairments(42)
    d2 = make_device_impairments(42)
    assert d1 == d2
    assert make_device_impairments(7) != d1


# ---------------------------------------------------------------------------
# estimator recovery (F1) — forward model is the oracle
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "gain_db,phase_deg",
    [(0.0, 0.0), (0.3, 0.0), (0.0, 2.0), (0.5, -3.0), (-0.4, 1.5)],
)
def test_iq_imbalance_roundtrip(proper_signal, gain_db, phase_deg):
    impaired = add_iq_imbalance(proper_signal, gain_db, phase_deg)
    est_gain, est_phase = estimate_iq_imbalance(impaired)
    # Gain recovers tightly. Phase has a sub-degree finite-sample floor from the
    # signal's own residual E[s^2] (documented in estimate_iq_imbalance); the
    # 0.3 deg tolerance reflects that floor, not estimator error.
    assert abs(est_gain - gain_db) < 0.05
    assert abs(est_phase - phase_deg) < 0.3


def test_image_ratio_is_rotation_invariant(proper_signal):
    """The image ratio must not move under an unknown carrier phase rotation --
    this is the property that makes it a receiver-robust fingerprint.
    """
    impaired = add_iq_imbalance(proper_signal, 0.5, -3.0)
    ratios = []
    for rot_deg in (0, 45, 90, 137, 200):
        rotated = impaired * np.exp(1j * np.deg2rad(rot_deg))
        ratios.append(iq_image_ratio(rotated))
    assert max(ratios) - min(ratios) < 1e-6


def test_image_ratio_grows_with_imbalance(proper_signal):
    small = iq_image_ratio(add_iq_imbalance(proper_signal, 0.2, 1.0))
    large = iq_image_ratio(add_iq_imbalance(proper_signal, 1.0, 5.0))
    assert large > small
    assert iq_image_ratio(proper_signal) < 1e-3  # balanced -> ~0


def test_cfo_ppm_conversion():
    # 2 kHz at 2.4 GHz carrier ~ 0.833 ppm
    ppm = estimate_cfo_ppm(2000.0, 2.4e9)
    assert abs(ppm - 0.8333) < 1e-3
    assert estimate_cfo_ppm(1000.0, 0.0) == 0.0


def test_phase_noise_variance_monotonic(proper_signal):
    """Higher linewidth -> larger measured phase-error variance."""
    low = add_phase_noise(proper_signal, 1e6, 10.0, seed=1)
    high = add_phase_noise(proper_signal, 1e6, 500.0, seed=1)
    v_low = estimate_phase_noise_variance(low, reference=proper_signal)
    v_high = estimate_phase_noise_variance(high, reference=proper_signal)
    assert v_high > v_low


# ---------------------------------------------------------------------------
# EVM / error cloud (F2)
# ---------------------------------------------------------------------------
def test_decide_symbols_qpsk():
    const = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]) / np.sqrt(2)
    rx = np.array([0.6 + 0.6j, -0.5 - 0.4j])
    decided = decide_symbols(rx, const)
    assert np.isclose(decided[0], (1 + 1j) / np.sqrt(2))
    assert np.isclose(decided[1], (-1 - 1j) / np.sqrt(2))


def test_zero_error_gives_zero_evm():
    const = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]) / np.sqrt(2)
    rng = np.random.default_rng(3)
    ref = const[rng.integers(0, 4, 500)]
    err = error_vector(ref, ref)
    stats = evm_stats(err)
    assert stats[0] < 1e-9  # evm_rms
    assert len(stats) == len(EVM_FEATURE_NAMES)


def test_evm_grows_with_noise():
    const = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]) / np.sqrt(2)
    rng = np.random.default_rng(4)
    ref = const[rng.integers(0, 4, 5000)]
    rx_low = ref + 0.01 * (rng.standard_normal(5000) + 1j * rng.standard_normal(5000))
    rx_high = ref + 0.10 * (rng.standard_normal(5000) + 1j * rng.standard_normal(5000))
    evm_low = evm_stats(error_vector(rx_low, ref))[0]
    evm_high = evm_stats(error_vector(rx_high, ref))[0]
    assert evm_high > evm_low


def test_evm_stats_of_nothing_is_the_nan_vector_without_warnings():
    # no symbols -> the same all-NaN EVM block fingerprint_vector emits when it
    # has no symbols, returned deliberately (np.mean([]) used to produce it by
    # accident, with a RuntimeWarning per moment)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stats = evm_stats(np.zeros(0, dtype=np.complex64))
    assert stats.shape == (len(EVM_FEATURE_NAMES),)
    assert np.isnan(stats).all()


def test_error_vector_shape_mismatch_raises():
    with pytest.raises(ValueError):
        error_vector(np.zeros(5, dtype=complex), np.zeros(4, dtype=complex))


# ---------------------------------------------------------------------------
# assembly (F4)
# ---------------------------------------------------------------------------
def test_fingerprint_vector_length_and_finite(proper_signal):
    vec, names = fingerprint_vector(
        proper_signal, sample_rate=1e6, carrier_hz=2.4e9, cfo_hz=500.0
    )
    assert names == FEATURE_NAMES
    assert vec.shape[0] == len(FEATURE_NAMES) == 14
    # impairment slots (first 5) are always finite; EVM slots NaN without symbols
    n_impair = len(FEATURE_NAMES) - len(EVM_FEATURE_NAMES)
    assert np.all(np.isfinite(vec[:n_impair]))
    assert np.all(np.isnan(vec[n_impair:]))


def test_fingerprint_vector_with_symbols(proper_signal):
    const = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]) / np.sqrt(2)
    rng = np.random.default_rng(5)
    ref = const[rng.integers(0, 4, 2000)]
    rx = ref + 0.02 * (rng.standard_normal(2000) + 1j * rng.standard_normal(2000))
    vec, names = fingerprint_vector(
        proper_signal, 1e6, 2.4e9, cfo_hz=0.0, rx_symbols=rx, ref_symbols=ref
    )
    assert np.all(np.isfinite(vec))


# ---------------------------------------------------------------------------
# channel-robustness guard (F5) — the honesty test
# ---------------------------------------------------------------------------
def test_fingerprint_separates_devices_across_channels():
    """Within-device feature spread (across channels) must be smaller than
    between-device spread. Otherwise the classifier learns the setup, not the
    device. This is the go/no-go for the whole approach.
    """
    rng = np.random.default_rng(11)
    fs, carrier = 1e6, 2.4e9
    n = 100000  # imbalance estimate is a sample mean; it needs samples to settle
    base = (
        (rng.integers(0, 2, n) * 2 - 1) + 1j * (rng.integers(0, 2, n) * 2 - 1)
    ).astype(np.complex64) / np.sqrt(2)

    # Use devices with clearly distinct signatures. (In reality device spread is
    # what it is; here we assert the *pipeline* can separate devices that DO
    # differ -- a weak feature on near-identical devices is a data problem, not a
    # pipeline bug. Real deployments raise separability by adding features and
    # samples, both of which this test exercises.)
    devices = [
        make_device_impairments(s) for s in (100, 200, 300, 400, 500)
    ]

    def features_for(device, channel_seed):
        # device signature, then a varying but non-destructive "channel":
        # CFO, scale, bulk phase rotation -- the effects apply_channel models.
        # Heavy AWGN is deliberately light here: it corrupts the E[r^2] statistic
        # the imbalance estimators read. Noise-robustness is a separate axis;
        # this test isolates channel *geometry*, which a fingerprint must survive.
        sig = apply_device_impairments(base, fs, device, carrier, seed=channel_seed)
        crng = np.random.default_rng(channel_seed)
        cfo = crng.uniform(-500, 500)
        rot = np.exp(1j * crng.uniform(0, 2 * np.pi))
        scale = crng.uniform(0.7, 1.3)
        idx = np.arange(n)
        sig = sig * (scale * rot) * np.exp(1j * 2 * np.pi * cfo * idx / fs)
        light = 0.005 * (crng.standard_normal(n) + 1j * crng.standard_normal(n))
        sig = (sig + light).astype(np.complex64)
        # Rotation-invariant imbalance + phase-noise variance: the two symbol-free
        # features that survive an unknown carrier phase. (Split gain/phase and
        # absolute CFO are intentionally excluded -- they rotate/shift with the
        # channel and would be the classic "learned the setup" trap.)
        return np.array(
            [iq_image_ratio(sig), estimate_phase_noise_variance(sig)]
        )

    n_chan = 8
    per_device = np.array(
        [[features_for(d, ch) for ch in range(n_chan)] for d in devices]
    )  # (n_dev, n_chan, n_feat)

    # Standardize each feature so the two features contribute comparably.
    flat = per_device.reshape(-1, per_device.shape[-1])
    mu, sd = flat.mean(0), flat.std(0) + 1e-12
    z = (per_device - mu) / sd

    # Nearest-centroid separability: assign each capture to the closest device
    # centroid; a device-dominated fingerprint classifies its own captures right.
    centroids = z.mean(axis=1)  # (n_dev, n_feat)
    correct = 0
    total = 0
    for di in range(len(devices)):
        for ci in range(n_chan):
            d2 = np.sum((centroids - z[di, ci]) ** 2, axis=1)
            if np.argmin(d2) == di:
                correct += 1
            total += 1
    accuracy = correct / total
    # Honest bar: with ONLY the two symbol-free features (image ratio + phase-
    # noise variance) and a realistic phase-noise+CFO channel, separability is
    # modest -- phase noise scrambles the E[r^2] statistic and the channel adds
    # jitter. The pipeline must still clearly beat chance (1/n_dev = 0.2). Strong
    # separability in practice comes from the SYMBOL-DOMAIN EVM/error-cloud
    # features (F2, which need synchronized symbols) plus many more captures;
    # this guard deliberately tests the weaker symbol-free path so a regression
    # that pushes it back toward chance is caught. If you raise this bar, add the
    # EVM features to `features_for` first.
    chance = 1.0 / len(devices)
    assert accuracy > 2.0 * chance, (
        f"separability at/near chance ({accuracy:.2f} vs chance {chance:.2f}) "
        "-- the symbol-free fingerprint has stopped discriminating"
    )


# ---------------------------------------------------------------------------
# polish additions: properness guard + flattened API
# ---------------------------------------------------------------------------
def test_improper_signal_warns():
    """OOK/BPSK-class (improper) input must trip the properness RuntimeWarning
    rather than silently returning modulation-as-device numbers."""
    ook = np.repeat(np.random.default_rng(0).integers(0, 2, 1000), 10).astype(
        np.complex64
    )
    with pytest.warns(RuntimeWarning, match="pseudo-covariance"):
        estimate_iq_imbalance(ook)


def test_proper_signal_does_not_warn(proper_signal):
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("error", RuntimeWarning)
        estimate_iq_imbalance(proper_signal)  # must not raise


def test_estimate_iq_imbalance_of_nothing_is_zero_without_warnings():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert estimate_iq_imbalance(np.zeros(0, dtype=np.complex64)) == (0.0, 0.0)


# --- the forward model's physics (mutation audit 2026-12-24: none of these
# --- were pinned; a sign-flipped CFO or a cubed |x| passed every test) ----
def test_phase_noise_increment_variance_is_two_pi_linewidth_over_fs():
    """Wiener phase: per-sample increment variance 2*pi*linewidth/fs, which
    gives a Lorentzian of that FWHM linewidth."""
    fs, lw, n = 1e6, 200.0, 400_000
    x = np.ones(n, np.complex64)
    y = add_phase_noise(x, fs, lw, seed=3)
    inc = np.diff(np.unwrap(np.angle(y).astype(np.float64)))
    # sample variance of 4e5 Gaussians: relative spread ~0.2 %
    assert np.var(inc) == pytest.approx(2 * np.pi * lw / fs, rel=0.02)
    # zero-mean: phase noise adds no frequency offset. The mean of 4e5
    # increments has std sqrt(var/n) = 0.035/632 = 5.6e-5 rad; 5 sigma:
    assert abs(np.mean(inc)) < 3e-4


def test_pa_model_is_the_documented_odd_order_polynomial():
    """y = sum_k c_k * x * |x|^(2k): at amplitude A the AM/AM-AM/PM gain is
    the constant sum_k c_k A^(2k) (docstring)."""
    coeffs = [1.0, -0.1 + 0.02j, 0.01]
    for a in (0.5, 1.0, 2.0):
        x = (a * np.exp(1j * np.linspace(0, 6, 64))).astype(np.complex64)
        y = add_pa_nonlinearity(x, coeffs)
        want = coeffs[0] + coeffs[1] * a ** 2 + coeffs[2] * a ** 4
        assert np.allclose(y / x, want, atol=1e-5), a
    # memoryless and per-sample: a two-level signal gets each level's gain
    x = np.r_[np.full(10, 0.5), np.full(10, 2.0)].astype(np.complex64)
    g = add_pa_nonlinearity(x, coeffs) / x
    assert np.allclose(g[:10], 0.975625 + 0.005j, atol=1e-5)
    assert np.allclose(g[10:], 0.76 + 0.08j, atol=1e-5)


def test_device_cfo_is_ppm_times_carrier_with_the_right_sign():
    from sdr_dsp.core.channel_impairments import DeviceImpairments
    fs, carrier = 1e6, 915e6
    dev = DeviceImpairments(iq_gain_db=0.0, iq_phase_deg=0.0, pa_coeffs=(1.0,),
                            phase_noise_hz=0.0, cfo_ppm=2.0)
    x = np.ones(50_000, np.complex64)
    y = apply_device_impairments(x, fs, dev, carrier)
    slope = np.polyfit(np.arange(len(y)), np.unwrap(np.angle(y)), 1)[0]
    assert slope * fs / (2 * np.pi) == pytest.approx(2e-6 * carrier, rel=1e-6)   # +1830 Hz


def test_evm_stats_match_independent_estimators():
    """Each feature against an outside formula: scipy.stats moments (biased,
    Fisher excess kurtosis -- what _moment_* compute), numpy variance and
    correlation, and the ref-RMS normalization. Exponential errors give
    non-trivial skew (2) and excess kurtosis (6)."""
    from scipy import stats
    from sdr_dsp.core.features.evm import evm_stats, EVM_FEATURE_NAMES
    rng = np.random.default_rng(8)
    n = 200_000
    ei = rng.exponential(0.1, n) - 0.1
    eq = 0.5 * ei + rng.standard_normal(n) * 0.05
    e = ei + 1j * eq
    # a 16-QAM reference (amplitude varies; rms 3, not 2, so scale**2 != 2*scale)
    lv = np.array([-3, -1, 1, 3])
    ref = 3 / np.sqrt(10) * (lv[rng.integers(0, 4, n)] + 1j * lv[rng.integers(0, 4, n)])
    rms = np.sqrt(np.mean(np.abs(ref) ** 2))
    v = dict(zip(EVM_FEATURE_NAMES, evm_stats(e, ref_symbols=ref, normalize=True), strict=True))
    assert v["evm_rms"] == pytest.approx(np.sqrt(np.mean(np.abs(e) ** 2)) / rms, rel=1e-9)
    assert v["evm_mean_mag"] == pytest.approx(np.mean(np.abs(e)) / rms, rel=1e-9)
    assert v["err_var_i"] == pytest.approx(np.var(ei) / rms ** 2, rel=1e-9)
    assert v["err_var_q"] == pytest.approx(np.var(eq) / rms ** 2, rel=1e-9)
    assert v["err_skew_i"] == pytest.approx(stats.skew(ei), rel=1e-9)
    assert v["err_kurt_i"] == pytest.approx(stats.kurtosis(ei), rel=1e-9)
    assert v["err_skew_i"] == pytest.approx(2.0, abs=0.1)         # exponential
    assert v["err_kurt_i"] == pytest.approx(6.0, abs=0.6)
    assert v["err_corr_iq"] == pytest.approx(np.corrcoef(ei, eq)[0, 1], rel=1e-9)


def test_image_ratio_and_imbalance_estimate_are_exact_for_known_imbalance():
    """For proper s and r = alpha*s + beta*conj(s): the image ratio is
    2|alpha*beta| / (|alpha|^2 + |beta|^2), and estimate_iq_imbalance's fixed
    point returns the gain and phase that produced it -- including the
    phase-dominated case its docstring says the naive c/2 guess gets wrong."""
    rng = np.random.default_rng(9)
    n = 1_000_000
    s = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)).astype(np.complex64)
    for g_db, ph in ((3.0, 10.0), (0.2, 15.0), (-1.5, -6.0)):
        g = 10 ** (g_db / 20)
        alpha = (1 + g * np.exp(-1j * np.deg2rad(ph))) / 2
        beta = (1 - g * np.exp(1j * np.deg2rad(ph))) / 2
        r = add_iq_imbalance(s, g_db, ph)
        want = 2 * abs(alpha * beta) / (abs(alpha) ** 2 + abs(beta) ** 2)
        assert iq_image_ratio(r) == pytest.approx(want, abs=3e-3)   # E[s^2] floor ~1e-3
        got_g, got_ph = estimate_iq_imbalance(r)
        assert got_g == pytest.approx(g_db, abs=0.03), (g_db, ph)
        assert got_ph == pytest.approx(ph, abs=0.2), (g_db, ph)


def test_phase_noise_variance_against_a_varying_reference():
    """err = angle(r * conj(ref)): the reference's own phase must cancel,
    so a QPSK reference with Gaussian phase jitter of variance s2 reads s2."""
    from sdr_dsp.core.features.impairments import estimate_phase_noise_variance
    rng = np.random.default_rng(10)
    n, s2 = 200_000, 0.01
    ref = np.exp(1j * (np.pi / 4 + np.pi / 2 * rng.integers(0, 4, n)))
    r = ref * np.exp(1j * rng.normal(0, np.sqrt(s2), n))
    assert estimate_phase_noise_variance(r, reference=ref) == pytest.approx(s2, rel=0.02)
    # no reference: the variance of the phase INCREMENTS -- a random walk of
    # increment variance s2 (plus a constant CFO, which differencing removes)
    walk = np.exp(1j * (np.cumsum(rng.normal(0, np.sqrt(s2), n)) + 0.3 * np.arange(n)))
    assert estimate_phase_noise_variance(walk) == pytest.approx(s2, rel=0.02)


def test_evm_stats_normalize_requires_reference():
    rx = np.array([1 + 1j, -1 - 1j], dtype=np.complex64)
    with pytest.raises(ValueError, match="normalize=True requires ref_symbols"):
        evm_stats(rx, normalize=True)


def test_evm_stats_normalize_divides_by_reference_rms():
    ref = np.array([2 + 0j, -2 + 0j, 0 + 2j, 0 - 2j], dtype=np.complex64)
    err = ref * 0.1                                # 10 % gain error, |ref| = 2
    normed = evm_stats(err, ref_symbols=ref, normalize=True)
    raw = evm_stats(err, ref_symbols=ref, normalize=False)
    i_rms = EVM_FEATURE_NAMES.index("evm_rms")
    assert raw[i_rms] == pytest.approx(0.2, rel=1e-6)
    assert normed[i_rms] == pytest.approx(0.1, rel=1e-6)   # divided by ref RMS 2


def test_impairment_estimators_on_silence():
    silent = np.zeros(128, dtype=np.complex64)
    assert iq_image_ratio(silent) == 0.0
    assert estimate_iq_imbalance(silent) == (0.0, 0.0)


FS = 1_000_000.0


def test_feature_estimators_are_quiet_on_empty_input():
    import warnings
    empty = np.zeros(0, np.complex64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert C.iq_image_ratio(empty) == 0.0
        assert np.isnan(C.estimate_phase_noise_variance(empty))
        vec, _names = C.fingerprint_vector(empty, FS, 915e6)
    assert len(vec) == len(C.FEATURE_NAMES)
