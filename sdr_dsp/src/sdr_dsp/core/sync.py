"""Recovery loops: carrier (phase/frequency) and symbol timing.

These are the composable primitives that coherent demods build on. They are
kept SEPARATE from the demods (Option B) so each can be tested and inspected on
its own -- you can watch a constellation snap into place, or plot a loop's error
signal converging, independent of any demodulator.

Honesty by design: every loop can return DIAGNOSTICS (per-sample error, the
running estimate, and a per-sample lock trace) plus a summary `locked` flag, and
can write that trace to CSV. Recovery loops do not always converge -- on noisy
real captures they may need parameter tuning or may not lock at all -- so the
library exposes the evidence rather than asserting success.

Loop parameters (loop_bw, damping) are exposed because tuning them IS the lesson
in how these loops behave; they are not hidden.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, overload

import numpy as np
from ._validate import one_of, positive


@dataclass
class LoopDiagnostics:
    """Per-sample evidence of a recovery loop's behavior.

    error:    the loop's error signal each sample (phase error, or timing
              error). Its settling toward ~0 is convergence.
    estimate: the running quantity the loop tracks (accumulated phase, or the
              fractional sample offset).
    lock:     per-sample boolean trace -- True where the error variance over a
              sliding window is below the lock threshold.
    locked:   summary -- True if the loop was locked over the final portion.
              This means the correction SETTLED, not that a signal is there:
              a narrow loop settles on noise too, so pair it with an energy
              or SNR check before trusting the output.
    """
    error: np.ndarray
    estimate: np.ndarray
    lock: np.ndarray
    locked: bool = False

    def to_csv(self, path: str | os.PathLike[str]) -> str:
        """Write the per-sample diagnostics to a CSV (sample, error, estimate,
        lock). Useful for plotting convergence outside the library."""
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["sample", "error", "estimate", "lock"])
            for i in range(len(self.error)):
                w.writerow([i, float(self.error[i]), float(self.estimate[i]),
                            int(self.lock[i])])
        return str(path)


def _loop_gains(loop_bw: float, damping: float) -> tuple[float, float]:
    """Proportional and integral gains of the second-order loop filter used
    by carrier_recovery, symbol_sync and pll (unit detector gain), from the
    normalized noise bandwidth B_n*T = loop_bw and the damping ratio
    (Rice, Digital Communications: A Discrete-Time Approach, 2009, eq. C.61):
        theta = loop_bw / (damping + 1/(4*damping))
        alpha = 4*damping*theta / (1 + 2*damping*theta + theta^2)
        beta  = 4*theta^2      / (1 + 2*damping*theta + theta^2)
    Measured on the carrier loop: the closed loop passes white phase jitter
    with gain 2*B_n, B_n = loop_bw to 1 % at 0.01 and 4.5 % at 0.05; a
    frequency ramp of R rad/sample^2 leaves a standing phase error R/beta.
    (tests/test_sync.py)
    """
    theta = loop_bw / (damping + 1.0 / (4.0 * damping))
    denom = 1.0 + 2.0 * damping * theta + theta * theta
    return (4.0 * damping * theta) / denom, (4.0 * theta * theta) / denom


def _lock_trace(
    error: np.ndarray, window: int = 200, threshold: float = 0.05
) -> tuple[np.ndarray, bool]:
    """Per-sample lock: error variance over a trailing window below threshold.

    Returns (lock_trace_bool, locked_summary). The summary checks the final
    quarter of the signal so a slow-to-converge loop still counts as locked if
    it settled by the end.
    """
    n = len(error)
    if n == 0:
        return np.zeros(0, dtype=bool), False
    lock = np.zeros(n, dtype=bool)
    # rolling variance via cumulative sums (cheap)
    e = np.asarray(error, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - window + 1)
        seg = e[lo:i + 1]
        if len(seg) >= max(10, window // 4):
            lock[i] = float(np.var(seg)) < threshold
    locked = bool(np.mean(lock[max(0, 3 * n // 4):]) > 0.5) if n >= 4 else False
    return lock, locked


def _timing_lock_trace(
    steps: Any, limit: float, window: int = 20
) -> tuple[np.ndarray, bool]:
    """Per-symbol lock for a TIMING loop: the correction it applies has settled.

    `steps` is the timing correction applied at each symbol, in samples (the
    loop's proportional + integral output). Over a trailing window its rms
    must be below `limit`. While the loop is pulling in a timing or rate
    offset the steps are large (up to the sps/4 clamp); once it tracks, they
    shrink to the TED's residual jitter.

    Why not the TED output: a TED is noisy even when the loop is perfectly
    locked (data-pattern "self-noise"), and its noise is what the loop filter
    exists to average out; the STEP is what survives that averaging.
    Why not the sampling phase (tau mod sps): tracking a rate error makes it
    drift against the nominal sps, and against the tracked period the modulus
    is numerically unstable for large tau.

    What this does NOT tell you: whether there is a signal. A narrow loop fed
    pure noise applies small random steps too, and at low SNR the steps on a
    real signal are no smaller. Lock here means "the loop has settled"; use
    capture_health / power detection to establish that something is there.
    """
    n = len(steps)
    if n == 0:
        return np.zeros(0, dtype=bool), False
    s2 = np.asarray(steps, dtype=np.float64) ** 2
    lock = np.zeros(n, dtype=bool)
    need = max(5, window // 4)
    limit2 = float(limit) ** 2
    for i in range(n):
        lo = max(0, i - window + 1)
        if i + 1 - lo >= need:
            lock[i] = float(np.mean(s2[lo:i + 1])) < limit2
    locked = bool(np.mean(lock[max(0, 3 * n // 4):]) > 0.5) if n >= 4 else False
    return lock, locked


# ---------------------------------------------------------------------------
# CARRIER RECOVERY
# ---------------------------------------------------------------------------
@overload
def carrier_recovery(
    iq: Any,
    method: str = "costas",
    order: int = 2,
    loop_bw: float = 0.01,
    damping: float = 0.707,
    diagnostics: Literal[False] = False,
    csv_path: str | os.PathLike[str] | None = None,
    lock_threshold: float = 0.05,
) -> np.ndarray: ...


@overload
def carrier_recovery(
    iq: Any,
    method: str = "costas",
    order: int = 2,
    loop_bw: float = 0.01,
    damping: float = 0.707,
    diagnostics: Literal[True] = ...,
    csv_path: str | os.PathLike[str] | None = None,
    lock_threshold: float = 0.05,
) -> tuple[np.ndarray, LoopDiagnostics]: ...


@overload
def carrier_recovery(
    iq: Any,
    method: str = "costas",
    order: int = 2,
    loop_bw: float = 0.01,
    damping: float = 0.707,
    diagnostics: bool = ...,
    csv_path: str | os.PathLike[str] | None = None,
    lock_threshold: float = 0.05,
) -> np.ndarray | tuple[np.ndarray, LoopDiagnostics]: ...


def carrier_recovery(
    iq: Any,
    method: str = "costas",
    order: int = 2,
    loop_bw: float = 0.01,
    damping: float = 0.707,
    diagnostics: bool = False,
    csv_path: str | os.PathLike[str] | None = None,
    lock_threshold: float = 0.05,
) -> np.ndarray | tuple[np.ndarray, LoopDiagnostics]:
    """Track and remove residual carrier phase/frequency offset. OUR code.

    Returns a phase-corrected copy of iq (constellation de-rotated). With
    diagnostics=True, returns (corrected, LoopDiagnostics). With csv_path set,
    also writes the diagnostics CSV.

    method:
      "costas"            : a Costas loop -- data-independent phase tracking.
                            order=2 for BPSK, order=4 for QPSK (the phase error
                            detector matches the modulation's symmetry).
      "decision_directed" : uses the nearest-symbol decision to form the error;
                            simpler, better at high SNR, needs order too.
    loop_bw, damping: second-order loop filter parameters. Smaller loop_bw =
      slower but steadier lock. These are exposed on purpose.
    order: 2 (BPSK-like) or 4 (QPSK-like) phase symmetry.

    Measured behaviour at the defaults (loop_bw 0.01, damping 0.707), on clean
    unit-rate symbols -- these numbers are pinned by tests/test_sync.py:
      pull-in range (CFO the loop acquires unaided): order 2 up to ~0.02
        cycles/sample, order 4 up to ~0.01 cycles/sample. Beyond that, remove
        the bulk of the offset first (estimate_cfo + frequency_shift) and let
        the loop clean up the residual.
      lock time for a 0.7 rad phase step: ~50 samples (order 2), ~200 (order 4).
      amplitude: the Costas detectors are normalized by the input rms, so the
        loop behaves identically at 0.01x and 100x full scale.
    """
    one_of("method", method, ("costas", "decision_directed"))
    if order not in (2, 4):
        raise ValueError(f"order must be 2 (BPSK-like) or 4 (QPSK-like), got {order!r}")
    positive("loop_bw", loop_bw)
    positive("damping", damping)
    iq = np.asarray(iq, dtype=np.complex64)
    n = len(iq)
    out = np.empty(n, dtype=np.complex64)
    err = np.zeros(n, dtype=np.float64)
    est = np.zeros(n, dtype=np.float64)
    if n == 0:
        diag = LoopDiagnostics(err, est, np.zeros(0, bool), False)
        return (out, diag) if diagnostics else out

    alpha, beta = _loop_gains(loop_bw, damping)

    # The Costas detectors below are LINEAR in the signal amplitude
    # (sign(I)*Q is |s|*sin(phase error)), so without normalization the loop
    # gains scale with the input level: a 100x stronger input ran 100x hotter
    # and lost lock, a 100x weaker one never acquired. Divide by the rms
    # amplitude so loop_bw means the same thing at any level. The
    # decision-directed detector is an angle and needs no normalization.
    rms = float(np.sqrt(np.mean(np.abs(iq) ** 2)))
    inv_rms = 1.0 / rms if rms > 0 else 1.0

    phase = 0.0
    freq = 0.0
    for i in range(n):
        s = iq[i] * np.exp(-1j * phase)        # de-rotate by current estimate
        out[i] = s
        # phase error detector
        if method == "costas":
            if order == 2:                      # BPSK: sign(I)*Q
                e = np.sign(np.real(s)) * np.imag(s) * inv_rms
            else:                               # QPSK order-4
                e = (np.sign(np.real(s)) * np.imag(s)
                     - np.sign(np.imag(s)) * np.real(s)) * inv_rms
        elif method == "decision_directed":
            # nearest constellation point (unit BPSK/QPSK) then phase diff
            if order == 2:
                dec = np.sign(np.real(s)) + 0j
            else:
                dec = (np.sign(np.real(s)) + 1j * np.sign(np.imag(s)))
            e = np.angle(s * np.conj(dec))
        else:
            raise ValueError(f"method must be 'costas' or 'decision_directed', got {method!r}")

        err[i] = e
        freq += beta * e
        phase += freq + alpha * e
        est[i] = phase

    if not (diagnostics or csv_path):
        # the lock trace is a per-sample sliding-window statistic that costs
        # several times what the loop itself does; skip it when nobody asked
        return out
    lock, locked = _lock_trace(err, threshold=lock_threshold)
    diag = LoopDiagnostics(err, est, lock, locked)
    if csv_path:
        diag.to_csv(csv_path)
    return (out, diag) if diagnostics else out


# ---------------------------------------------------------------------------
# SYMBOL TIMING RECOVERY
# ---------------------------------------------------------------------------

# Nominal S-curve slope of each timing-error detector: mean TED output per
# sample of timing offset, at unit signal power, measured on RRC (beta 0.35,
# span 8) BPSK after a matched filter. Dividing the TED output by this puts the
# loop error in SAMPLES, so one loop_bw gives comparable dynamics across
# methods. These are nominal: a different pulse shape moves them by tens of
# percent, which the loop tolerates (it shifts the effective bandwidth, not the
# sign). tests/test_sync.py re-measures them and fails if they drift by >2x.
TED_GAIN = {"gardner": 0.13, "early_late": 0.13, "mueller_muller": 0.30}


@overload
def symbol_sync(
    iq: Any,
    samples_per_symbol: float,
    method: str = "gardner",
    loop_bw: float = 0.01,
    damping: float = 0.707,
    diagnostics: Literal[False] = False,
    csv_path: str | os.PathLike[str] | None = None,
    lock_threshold: float | None = None,
) -> np.ndarray: ...


@overload
def symbol_sync(
    iq: Any,
    samples_per_symbol: float,
    method: str = "gardner",
    loop_bw: float = 0.01,
    damping: float = 0.707,
    diagnostics: Literal[True] = ...,
    csv_path: str | os.PathLike[str] | None = None,
    lock_threshold: float | None = None,
) -> tuple[np.ndarray, LoopDiagnostics]: ...


@overload
def symbol_sync(
    iq: Any,
    samples_per_symbol: float,
    method: str = "gardner",
    loop_bw: float = 0.01,
    damping: float = 0.707,
    diagnostics: bool = ...,
    csv_path: str | os.PathLike[str] | None = None,
    lock_threshold: float | None = None,
) -> np.ndarray | tuple[np.ndarray, LoopDiagnostics]: ...


def symbol_sync(
    iq: Any,
    samples_per_symbol: float,
    method: str = "gardner",
    loop_bw: float = 0.01,
    damping: float = 0.707,
    diagnostics: bool = False,
    csv_path: str | os.PathLike[str] | None = None,
    lock_threshold: float | None = None,
) -> np.ndarray | tuple[np.ndarray, LoopDiagnostics]:
    """Recover symbol timing: pick the best sampling instant per symbol. OUR code.

    Returns the symbol-spaced samples (one complex value per recovered symbol).
    With diagnostics=True, returns (symbols, LoopDiagnostics) where the error is
    the timing-error-detector output in samples and the estimate is the
    fractional sampling offset (tau modulo the nominal sps; it drifts when the
    loop is tracking a symbol-rate error, which is the loop doing its job).
    `lock` / `locked` mean the loop has SETTLED: the rms timing correction it
    applies per symbol, over a 20-symbol window, is below lock_threshold
    samples (default sps/16 -- 0.5 sample at 8 sps, which the loop meets at
    5 dB SNR while still decoding BPSK without error). Lock does not mean a
    signal is present: a narrow loop on pure noise settles too. Establish
    presence separately (capture_health, power detection).

    method:
      "gardner"        : Gardner TED -- carrier-independent, needs ~2 sps.
      "early_late"     : early-late gate -- simple, intuitive.
      "mueller_muller" : Mueller & Muller -- 1 sps, decision-aided.
    samples_per_symbol: nominal sps (from estimate_symbol_rate or known rate).
    loop_bw, damping: normalized loop bandwidth (fraction of the symbol rate)
      and damping ratio of the second-order loop filter -- the same
      parametrization as carrier_recovery, so 0.01 means the same thing in
      both. The loop filter has a proportional path (phase) and an integral
      path (symbol-rate error), so a steady sps mismatch is tracked out, not
      carried as a standing error.

    How the TED output is conditioned before it drives the loop:
      * normalized by the signal's mean power -- every TED here scales with
        |x|^2, so without this a strong input would overshoot and skip symbols;
      * scaled by the TED's nominal S-curve slope (TED_GAIN below, measured on
        RRC beta=0.35 pulses after a matched filter), so the error is in units
        of SAMPLES of timing offset and loop_bw is comparable across methods;
      * each correction clamped to +/- sps/4.

    Measured pull-in -- the symbol-rate error acquired within a 400-symbol
    burst in 10 of 10 random bit patterns (clean RRC BPSK, matched-filtered),
    pinned by tests/test_sync.py:
                        loop_bw 0.01   0.02    0.05
        gardner           +/-0.5%    1.0%    2.0%
        mueller_muller    +/-0.5%    1.5%    3.0%
        early_late        +/-0.25%   0.5%    unstable -- keep it <= 0.02
    Larger errors are acquired on SOME patterns (Gardner takes 1% at 0.01
    about one burst in five); for a dependable lock either widen the loop or
    hand it a better sps from estimate_symbol_rate. In 5 dB noise all three
    lock on most bursts and cycle-slip on roughly one in ten.

    Cost in AWGN, Gardner at 4 sps on RRC QPSK/BPSK (tests/test_ber_theory.py
    pins the chain within 1 dB of theory): the loop's timing jitter costs
    ~0.2 dB of Eb/N0 against ideal sampling at loop_bw 0.01, ~0.05 dB at
    0.002. Over 200k symbols, BPSK at 3 dB Eb/N0 slipped a symbol 4 times at
    loop_bw 0.01 and never at 0.005; at 5 dB, and for QPSK at 3 dB, none.
    So: a wide loop to acquire, a narrow one for long low-SNR streams.
    early_late is the classic early-late gate; on random data its +/-T/4 taps
    see uncancelled ISI from neighbouring symbols (high "self-noise"), so it
    tracks the least and should be read as the teaching baseline. Gardner is
    carrier-phase-independent (use it before carrier recovery); Mueller &
    Muller is decision-directed (use it after, or on a clean constellation).
    """
    one_of("method", method, tuple(TED_GAIN))
    sps = positive("samples_per_symbol", samples_per_symbol)
    positive("loop_bw", loop_bw)
    positive("damping", damping)
    iq = np.asarray(iq, dtype=np.complex64)
    n = len(iq)
    if n < 2 * sps:
        empty = np.zeros(0, dtype=np.complex64)
        if diagnostics:
            return empty, LoopDiagnostics(np.zeros(0), np.zeros(0),
                                          np.zeros(0, bool), False)
        return empty

    # power normalization + S-curve gain (see docstring); an all-zero input has
    # no timing to recover, so leave the scale at 1 and let the loop idle
    power = float(np.mean(np.abs(iq) ** 2))
    norm = (1.0 / power if power > 0 else 1.0) / TED_GAIN[method]
    # proportional (timing phase) and integral (symbol-rate error) gains,
    # the same loop filter as carrier_recovery
    alpha, beta = _loop_gains(loop_bw, damping)
    max_step = sps / 4.0

    def interp(pos: float) -> Any:
        # linear interpolation at fractional sample position pos
        idx = int(np.floor(pos))
        frac = pos - idx
        if idx < 0:
            return iq[0]
        if idx + 1 >= n:
            return iq[min(idx, n - 1)]
        return iq[idx] * (1 - frac) + iq[idx + 1] * frac

    out = []
    errs = []
    ests = []
    prev_sym = 0 + 0j
    prev_decision = 1 + 0j
    half = sps / 2.0

    # tau is the current sampling position (in samples); advances by ~sps each
    # symbol, nudged by the timing error. `rate` is the integrator: the loop's
    # running estimate of the symbol-period error, in samples per symbol.
    # Sampling starts at sample 0: after a centered matched filter symbol k
    # peaks at k*sps, so starting one symbol in would drop symbol 0 of every
    # burst.
    tau = 0.0
    rate = 0.0
    steps = []
    first = True
    while tau < n - 1:
        sample = interp(tau)
        # Sign convention for every TED: sampling LATE (tau past the symbol
        # peak) must give a NEGATIVE error, because the loop applies
        # tau += sps + correction. tests/test_sync.py measures each S-curve.
        if method == "gardner":
            # Gardner TED: midpoint sample between this symbol and the previous
            mid = interp(tau - half)
            e = float(np.real(np.conj(mid) * (prev_sym - sample)))
        elif method == "early_late":
            # early-late gate, projected onto the current symbol so the sign
            # survives random data: late sampling puts the EARLY tap nearer
            # the peak, so late - early is negative. (An earlier version used
            # |late| - |early| times sign(I), whose S-curve on random data was
            # ~20x weaker AND inverted -- the loop could hold nominal timing
            # but never track a rate error.)
            d = sps / 4.0
            early = interp(tau - d)
            late = interp(tau + d)
            e = float(np.real(np.conj(sample) * (late - early)))
        else:  # mueller_muller
            # decision-directed, both rails (the real-only form worked for
            # BPSK but threw away half of QPSK's timing information)
            dec = np.sign(np.real(sample)) + 1j * np.sign(np.imag(sample))
            e = float(np.real(np.conj(prev_decision) * sample
                              - np.conj(dec) * prev_sym))
            prev_decision = dec

        if first and method != "early_late":
            # Gardner and M&M compare against the previous symbol; the first
            # symbol has none, so it contributes no timing error.
            e = 0.0
        first = False
        e = e * norm                              # -> samples of timing error
        out.append(sample)
        errs.append(e)
        prev_sym = sample
        # advance one symbol, corrected by the loop filter; the integrator is
        # bounded so a burst of bad TED samples can't run the rate away
        rate = float(np.clip(rate + beta * e, -max_step, max_step))
        step = float(np.clip(rate + alpha * e, -max_step, max_step))
        tau += sps + step
        steps.append(step - rate)        # the correction beyond the tracked rate
        ests.append(tau % sps)

    syms = np.array(out, dtype=np.complex64)
    if not (diagnostics or csv_path):
        return syms                      # no one asked for the lock trace
    err = np.array(errs, dtype=np.float64)
    est = np.array(ests, dtype=np.float64)
    limit = sps / 16.0 if lock_threshold is None else float(lock_threshold)
    lock, locked = _timing_lock_trace(steps, limit, window=20)
    diag = LoopDiagnostics(err, est, lock, locked)
    if csv_path:
        diag.to_csv(csv_path)
    return (syms, diag) if diagnostics else syms


# ---------------------------------------------------------------------------
# PHASE-LOCKED LOOP
# ---------------------------------------------------------------------------
class PLLResult(NamedTuple):
    """output: the input de-rotated by the loop's phase (a locked tone sits
    at 0 Hz, phase 0; complex64). phase_rad: the NCO phase per sample.
    freq_hz: the NCO frequency per sample (the tracked tone's frequency
    once locked). error: the phase detector output (radians)."""

    output: np.ndarray
    phase_rad: np.ndarray
    freq_hz: np.ndarray
    error: np.ndarray


def pll(
    iq: Any,
    sample_rate: float,
    loop_bw: float = 0.01,
    damping: float = 0.707,
    initial_hz: float = 0.0,
) -> PLLResult:
    """Second-order phase-locked loop on a tone or residual carrier. OUR code.

    Locks an NCO to the strongest tone near ``initial_hz`` and follows it:
    an AM carrier, the FM stereo pilot (after filtering to it), a CW beacon,
    a reference tone for clock measurement. The phase detector is the exact
    angle of ``x * exp(-j*phase)``, so it works for any amplitude. For
    modulated signals use carrier_recovery (its detectors ignore the data);
    this loop expects an unmodulated carrier.

    loop_bw, damping: as carrier_recovery (normalized to the sample rate).
    Pull-in is about +/- 2*loop_bw*sample_rate around initial_hz; for a tone
    further away start from estimate_cfo. Per-sample Python loop: ~1 s per
    million samples.
    """
    fs = positive("sample_rate", sample_rate)
    positive("loop_bw", loop_bw)
    positive("damping", damping)
    x = np.asarray(iq, dtype=np.complex64)
    n = len(x)
    out = np.empty(n, np.complex64)
    ph = np.empty(n)
    fr = np.empty(n)
    er = np.empty(n)
    alpha, beta = _loop_gains(loop_bw, damping)
    phase = 0.0
    freq = 2 * np.pi * float(initial_hz) / fs        # rad/sample
    for i in range(n):
        s = x[i] * np.exp(-1j * phase)
        e = float(np.angle(s)) if s != 0 else 0.0
        out[i] = s
        ph[i] = phase
        er[i] = e
        freq += beta * e
        fr[i] = freq
        phase += freq + alpha * e
    return PLLResult(out, ph, fr * fs / (2 * np.pi), er)
