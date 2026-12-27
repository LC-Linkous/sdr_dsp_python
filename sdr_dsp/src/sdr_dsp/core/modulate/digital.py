"""Digital modulators: the transmit-side inverses of the digital demods.

Each turns a bit (or symbol) stream into IQ. OOK and FSK are the robust,
constant-or-simple-envelope schemes -- the best first candidates for real
hardware. BPSK/QPSK carry bits in phase and pair with the recovery layer on
receive. All are verified by round-tripping through their demods.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .shaping import pulse_shape
from .._validate import bits as _bits, positive, positive_int


def ook_modulate(
    bits: Any,
    samples_per_symbol: int,
    high: float = 1.0,
    low: float = 0.0,
    pad_symbols: int = 0,
) -> np.ndarray:
    """On-off keying: bit 1 -> carrier on, bit 0 -> off. Inverse of ook_slice.

    The simplest digital modulation. Each bit becomes samples_per_symbol samples
    at amplitude `high` (for 1) or `low` (for 0). ook_envelope + ook_slice
    recover the bits by thresholding the magnitude.

    bits:               sequence of 0/1.
    samples_per_symbol: samples per bit.
    pad_symbols:        symbols of silence appended to EACH end of the burst
                        (default 0: exact legacy output). The first/last
                        symbols of an unpadded burst sit flush against the
                        buffer edges, where instantaneous-frequency and filter
                        edge effects corrupt them -- a loopback at zero delay
                        hides this; any real capture (arbitrary delay, burst
                        embedded in noise) exposes it. Use >= 4 for anything
                        leaving a same-buffer loopback.

    Returns complex64 baseband (real-valued amplitude, zero phase).
    """
    bits = _bits("bits", bits)
    sps = positive_int("samples_per_symbol", samples_per_symbol)
    levels = np.where(bits == 1, high, low).astype(np.float64)
    iq = np.repeat(levels, sps).astype(np.complex64)
    return _pad(iq, pad_symbols, sps)


def fsk_modulate(
    bits: Any,
    sample_rate: float,
    samples_per_symbol: int,
    deviation_hz: float,
    pad_symbols: int = 0,
) -> np.ndarray:
    """Binary FSK: bit selects one of two frequencies. Inverse of fsk_demod.

    Bit 1 -> +deviation_hz, bit 0 -> -deviation_hz, encoded as a continuous-phase
    frequency shift (CPFSK -- the phase is integrated so there are no jumps,
    which keeps the spectrum clean). fsk_demod recovers bits from the
    instantaneous frequency's sign.

    bits:               sequence of 0/1.
    sample_rate:        sample rate in Hz.
    samples_per_symbol: samples per bit.
    deviation_hz:       frequency shift magnitude (match the demod's threshold).
    pad_symbols:        symbols of silence appended to EACH end of the burst
                        (default 0: exact legacy output). The first/last
                        symbols of an unpadded burst sit flush against the
                        buffer edges, where instantaneous-frequency and filter
                        edge effects corrupt them -- a loopback at zero delay
                        hides this; any real capture (arbitrary delay, burst
                        embedded in noise) exposes it. Use >= 4 for anything
                        leaving a same-buffer loopback.

    Returns complex64 IQ, unit magnitude within the burst (FSK is
    constant-envelope); the pad regions are silence.
    """
    bits = _bits("bits", bits)
    sps = positive_int("samples_per_symbol", samples_per_symbol)
    positive("deviation_hz", deviation_hz)
    positive("sample_rate", sample_rate)
    # per-sample frequency: +dev for 1, -dev for 0
    freqs = np.where(bits == 1, deviation_hz, -deviation_hz).astype(np.float64)
    inst_freq = np.repeat(freqs, sps)
    # continuous phase = running integral of frequency
    phase = 2 * np.pi * np.cumsum(inst_freq) / float(sample_rate)
    iq = np.exp(1j * phase).astype(np.complex64)
    return _pad(iq, pad_symbols, sps)


def bpsk_modulate(
    bits: Any,
    samples_per_symbol: int = 1,
    pulse_shaping: bool = False,
    beta: float = 0.35,
    span_symbols: int = 8,
    pad_symbols: int = 0,
) -> np.ndarray:
    """BPSK: bit 1 -> +1, bit 0 -> -1 (phase 0 or pi). Inverse of bpsk_demod.

    Carries one bit per symbol in the carrier phase. With pulse_shaping=False the
    symbols are held rectangular (sps samples each); with pulse_shaping=True they
    are RRC-shaped for a bandlimited spectrum (use a matched RRC filter on
    receive). bpsk_demod recovers bits from the real part's sign: positive is
    a 1, negative a 0 -- the mapping above is that convention, written out.

    bits:               sequence of 0/1.
    samples_per_symbol: samples per symbol (1 = one sample per symbol).
    pulse_shaping:      RRC-shape the symbols if True.

    Returns complex64 baseband.
    """
    bits = _bits("bits", bits)
    positive_int("samples_per_symbol", samples_per_symbol)
    # match bpsk_demod's convention: +1 -> bit 1, -1 -> bit 0
    symbols = np.where(bits == 1, 1.0, -1.0).astype(np.complex64)
    iq = _emit(symbols, samples_per_symbol, pulse_shaping, beta, span_symbols)
    return _pad(iq, pad_symbols, samples_per_symbol)


def qpsk_modulate(
    bits: Any,
    samples_per_symbol: int = 1,
    pulse_shaping: bool = False,
    beta: float = 0.35,
    span_symbols: int = 8,
    gray: bool = True,
    pad_symbols: int = 0,
) -> np.ndarray:
    """QPSK: 2 bits per symbol, Gray-coded quadrants. Inverse of qpsk_demod.

    Pairs of bits map to the four points (1+1j, -1+1j, -1-1j, 1-1j)/sqrt(2) via
    the same Gray convention qpsk_demod uses, so the round-trip is exact. The
    bit count must be even (QPSK consumes bits in pairs); an odd count is a
    ValueError rather than a silently dropped bit.

    bits:               sequence of 0/1 (length must be even).
    samples_per_symbol: samples per symbol.
    pulse_shaping:      RRC-shape the symbols if True.
    gray:               use Gray coding (match the demod).

    Returns complex64 baseband.
    """
    bits = _bits("bits", bits)
    positive_int("samples_per_symbol", samples_per_symbol)
    if len(bits) % 2:
        # QPSK consumes bits in pairs. Dropping the odd one silently (as an
        # earlier version did) loses data the caller thinks was sent.
        raise ValueError(f"qpsk_modulate needs an even number of bits, got {len(bits)}; "
                         "pad with a 0 or drop one yourself")
    pairs = bits.reshape(-1, 2)
    # Gray-coded map matching qpsk_demod's quadrant convention
    gray_map = {(0, 0): 1 + 1j, (0, 1): -1 + 1j,
                (1, 1): -1 - 1j, (1, 0): 1 - 1j}
    bin_map = {(0, 0): 1 + 1j, (0, 1): -1 + 1j,
               (1, 0): -1 - 1j, (1, 1): 1 - 1j}
    m = gray_map if gray else bin_map
    pts = np.array([m[(int(a), int(b))] for a, b in pairs],
                   dtype=np.complex64) / np.sqrt(2)
    iq = _emit(pts, samples_per_symbol, pulse_shaping, beta, span_symbols)
    return _pad(iq, pad_symbols, samples_per_symbol)


def _emit(
    symbols: np.ndarray, sps: int, pulse_shaping: bool, beta: float, span_symbols: int
) -> np.ndarray:
    """Render symbols to baseband: rectangular hold or RRC pulse shaping."""
    sps = int(sps)
    if pulse_shaping:
        return pulse_shape(symbols, sps, span_symbols=span_symbols, beta=beta)
    if sps == 1:
        return np.asarray(symbols, dtype=np.complex64)
    return np.repeat(symbols, sps).astype(np.complex64)


def _pad(iq: np.ndarray, pad_symbols: int, sps: int) -> np.ndarray:
    """Wrap IQ in pad_symbols of silence per side (see pad_symbols docs)."""
    n = int(pad_symbols) * int(sps)
    if n <= 0:
        return iq
    z = np.zeros(n, dtype=np.complex64)
    return np.concatenate([z, iq, z])


# --- the rest of the demods' inverses ----------------------------------------
# Each mapping is the demod's documented convention, written out, so
# demod(modulate(bits)) == bits exactly (tests/test_modulators.py).
_GRAY3 = [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0),
          (1, 1, 0), (1, 1, 1), (1, 0, 1), (1, 0, 0)]
_GRAY2_LEVEL = {(0, 0): -3, (0, 1): -1, (1, 1): 1, (1, 0): 3}
_GRAY2_QUAD = {(0, 0): 0, (0, 1): 1, (1, 1): 2, (1, 0): 3}


def _groups(bits: np.ndarray, k: int, name: str) -> np.ndarray:
    if len(bits) % k:
        raise ValueError(f"{name} needs a multiple of {k} bits, got {len(bits)}; "
                         "pad with zeros yourself")
    return bits.reshape(-1, k)


def psk8_modulate(
    bits: Any,
    samples_per_symbol: int = 1,
    pulse_shaping: bool = False,
    beta: float = 0.35,
    span_symbols: int = 8,
    pad_symbols: int = 0,
) -> np.ndarray:
    """8-PSK: 3 Gray-coded bits per symbol, sector k at phase k*45 degrees.
    Inverse of psk8_demod. len(bits) must be a multiple of 3.
    Returns complex64, unit magnitude symbols."""
    b = _bits("bits", bits)
    positive_int("samples_per_symbol", samples_per_symbol)
    lut = {v: i for i, v in enumerate(_GRAY3)}
    sec = np.array([lut[(int(g[0]), int(g[1]), int(g[2]))]
                    for g in _groups(b, 3, "psk8_modulate")])
    pts = np.exp(1j * np.pi / 4 * sec).astype(np.complex64)
    iq = _emit(pts, samples_per_symbol, pulse_shaping, beta, span_symbols)
    return _pad(iq, pad_symbols, samples_per_symbol)


def qam16_modulate(
    bits: Any,
    samples_per_symbol: int = 1,
    pulse_shaping: bool = False,
    beta: float = 0.35,
    span_symbols: int = 8,
    pad_symbols: int = 0,
) -> np.ndarray:
    """16-QAM: 4 bits per symbol, 2 Gray-coded bits per axis (I first) on
    levels {-3, -1, +1, +3}, scaled to unit average power (/sqrt(10)).
    Inverse of qam16_demod. len(bits) must be a multiple of 4."""
    b = _bits("bits", bits)
    positive_int("samples_per_symbol", samples_per_symbol)
    g = _groups(b, 4, "qam16_modulate")
    i = np.array([_GRAY2_LEVEL[(int(x[0]), int(x[1]))] for x in g])
    q = np.array([_GRAY2_LEVEL[(int(x[2]), int(x[3]))] for x in g])
    pts = ((i + 1j * q) / np.sqrt(10)).astype(np.complex64)
    iq = _emit(pts, samples_per_symbol, pulse_shaping, beta, span_symbols)
    return _pad(iq, pad_symbols, samples_per_symbol)


def dbpsk_modulate(
    bits: Any,
    samples_per_symbol: int = 1,
    pulse_shaping: bool = False,
    beta: float = 0.35,
    span_symbols: int = 8,
    pad_symbols: int = 0,
) -> np.ndarray:
    """Differential BPSK: bit 1 flips the phase by pi, bit 0 keeps it.
    A reference symbol (phase 0) goes first, so N bits give N + 1 symbols;
    dbpsk_demod returns the N bits from them. Needs no carrier phase on
    receive."""
    b = _bits("bits", bits)
    positive_int("samples_per_symbol", samples_per_symbol)
    ph = np.pi * np.cumsum(np.r_[0, b.astype(np.int64)])
    pts = np.exp(1j * ph).astype(np.complex64)
    iq = _emit(pts, samples_per_symbol, pulse_shaping, beta, span_symbols)
    return _pad(iq, pad_symbols, samples_per_symbol)


def dqpsk_modulate(
    bits: Any,
    samples_per_symbol: int = 1,
    pulse_shaping: bool = False,
    beta: float = 0.35,
    span_symbols: int = 8,
    pad_symbols: int = 0,
) -> np.ndarray:
    """Differential QPSK: each Gray-coded bit pair is a phase STEP of
    0 / +90 / 180 / -90 degrees (00, 01, 11, 10), dqpsk_demod's convention.
    A reference symbol goes first (N bits -> N/2 + 1 symbols)."""
    b = _bits("bits", bits)
    positive_int("samples_per_symbol", samples_per_symbol)
    steps = np.array([_GRAY2_QUAD[(int(x[0]), int(x[1]))]
                      for x in _groups(b, 2, "dqpsk_modulate")], dtype=np.int64)
    pts = np.exp(1j * np.pi / 2 * np.cumsum(np.r_[0, steps])).astype(np.complex64)
    iq = _emit(pts, samples_per_symbol, pulse_shaping, beta, span_symbols)
    return _pad(iq, pad_symbols, samples_per_symbol)


def nask_modulate(
    symbols: Any, samples_per_symbol: int, levels: Any = (0.0, 1 / 3, 2 / 3, 1.0),
    pad_symbols: int = 0,
) -> np.ndarray:
    """M-ASK: symbol index k (0..M-1) -> amplitude levels[k]. Inverse of
    nask_slice (pass the same levels). The default is 4 evenly spaced
    levels from off to full scale."""
    lv = np.atleast_1d(np.asarray(levels, dtype=np.float64))
    if lv.ndim != 1 or len(lv) < 2:
        raise ValueError(f"levels must be >= 2 amplitudes, got {levels!r}")
    s = np.asarray(symbols)
    if s.size and (not np.issubdtype(s.dtype, np.integer) or s.min() < 0 or s.max() >= len(lv)):
        raise ValueError(f"symbols must be integers in 0..{len(lv) - 1}")
    sps = positive_int("samples_per_symbol", samples_per_symbol)
    iq = np.repeat(lv[s.astype(np.int64)], sps).astype(np.complex64)
    return _pad(iq, pad_symbols, sps)


def fsk_modulate_nlevel(
    symbols: Any, sample_rate: float, samples_per_symbol: int, deviations_hz: Any,
    pad_symbols: int = 0,
) -> np.ndarray:
    """M-FSK (continuous phase): symbol index k -> frequency deviations_hz[k].
    Inverse of fsk_demod_nlevel with thresholds=deviations_hz. 4-FSK as in
    DMR/P25 is deviations_hz=(-3d, -d, d, 3d)."""
    positive("sample_rate", sample_rate)
    dv = np.atleast_1d(np.asarray(deviations_hz, dtype=np.float64))
    if dv.ndim != 1 or len(dv) < 2:
        raise ValueError(f"deviations_hz must be >= 2 frequencies, got {deviations_hz!r}")
    s = np.asarray(symbols)
    if s.size and (not np.issubdtype(s.dtype, np.integer) or s.min() < 0 or s.max() >= len(dv)):
        raise ValueError(f"symbols must be integers in 0..{len(dv) - 1}")
    sps = positive_int("samples_per_symbol", samples_per_symbol)
    f = np.repeat(dv[s.astype(np.int64)], sps)
    iq = np.exp(2j * np.pi * np.cumsum(f) / float(sample_rate)).astype(np.complex64)
    return _pad(iq, pad_symbols, sps)


def gfsk_modulate(
    bits: Any,
    sample_rate: float,
    samples_per_symbol: int,
    deviation_hz: float,
    bt: float = 0.5,
    span_symbols: int = 4,
    pad_symbols: int = 0,
) -> np.ndarray:
    """Gaussian FSK: the +/-1 bit stream is smoothed by a Gaussian pulse
    before frequency modulation, which narrows the spectrum (Bluetooth:
    BT 0.5, h 0.32; many ISM sensors and pagers similar). Bit 1 -> +dev.
    bt: bandwidth-time product of the Gaussian (smaller = narrower spectrum,
    more ISI). fsk_demod demodulates it (use channel_bw_hz and
    smooth_samples, as for FSK)."""
    from .shaping import gaussian_taps
    b = _bits("bits", bits)
    sps = positive_int("samples_per_symbol", samples_per_symbol)
    positive("sample_rate", sample_rate)
    positive("deviation_hz", deviation_hz)
    nrz = np.repeat(np.where(b == 1, 1.0, -1.0), sps)
    g = gaussian_taps(sps, bt, span_symbols)
    # centred convolution: the pulse's delay removed, the length unchanged
    sm = np.convolve(nrz, g, mode="full")[(len(g) - 1) // 2:][: len(nrz)]
    phase = 2 * np.pi * deviation_hz * np.cumsum(sm) / float(sample_rate)
    return _pad(np.exp(1j * phase).astype(np.complex64), pad_symbols, sps)


def msk_modulate(
    bits: Any, sample_rate: float, samples_per_symbol: int, pad_symbols: int = 0
) -> np.ndarray:
    """Minimum-shift keying: continuous-phase FSK with modulation index 0.5
    (deviation = symbol_rate / 4), the narrowest orthogonal FSK, and
    constant envelope. Equivalent to fsk_modulate with deviation_hz =
    sample_rate / (4 * samples_per_symbol); GMSK is gfsk_modulate with that
    deviation and bt=0.3 (GSM)."""
    sps = positive_int("samples_per_symbol", samples_per_symbol)
    positive("sample_rate", sample_rate)
    return fsk_modulate(bits, sample_rate, sps, sample_rate / (4.0 * sps), pad_symbols)
