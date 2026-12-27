"""Synthetic signal generators: ground truth we control, for testing demod
and DSP correctness without hardware. Each returns complex64 baseband IQ.
"""

from __future__ import annotations

import numpy as np


def tone(freq_hz, sample_rate, n, amp=1.0, phase=0.0):
    """A pure complex exponential at freq_hz, starting at phase (radians).
    The simplest test signal."""
    t = np.arange(n) / float(sample_rate)
    if phase:
        return (amp * np.exp(1j * (2 * np.pi * freq_hz * t + phase))).astype(np.complex64)
    return (amp * np.exp(2j * np.pi * freq_hz * t)).astype(np.complex64)


def noise(n, sigma=1.0, seed=0):
    """Complex white Gaussian noise."""
    rng = np.random.default_rng(seed)
    return (rng.normal(0, sigma, n)
            + 1j * rng.normal(0, sigma, n)).astype(np.complex64)


def fm_signal(message_hz, deviation_hz, sample_rate, n, amp=1.0):
    """FM-modulate a single-tone message onto a baseband carrier.

    Returns (iq, message) so a demod test can compare recovered audio against
    the known message. The instantaneous phase is the integral of the
    frequency, which for a cosine message of frequency fm is:
        phase(t) = 2*pi * (deviation/fm) * sin(2*pi*fm*t)
    """
    t = np.arange(n) / float(sample_rate)
    message = np.cos(2 * np.pi * message_hz * t)
    # integrate message -> phase. For cos(2*pi*fm*t), integral is
    # sin(2*pi*fm*t)/(2*pi*fm); scaled by 2*pi*deviation.
    phase = 2 * np.pi * deviation_hz * np.sin(2 * np.pi * message_hz * t) / (
        2 * np.pi * message_hz)
    iq = (amp * np.exp(1j * phase)).astype(np.complex64)
    return iq, message.astype(np.float64)


def ook_burst(bits, samples_per_bit, sample_rate, amp=1.0, noise_sigma=0.0,
              seed=0):
    """On-off-keyed burst: each bit held for samples_per_bit samples.

    Returns (iq, bits) where iq is amp (carrier-on) or ~0 (carrier-off) per bit.
    A demod test recovers the bits from the envelope.
    """
    bits = np.asarray(bits, dtype=np.uint8)
    env = np.repeat(bits.astype(np.float64), samples_per_bit) * amp
    n = len(env)
    # put it on a small carrier offset so it's realistic baseband IQ
    t = np.arange(n) / float(sample_rate)
    carrier = np.exp(2j * np.pi * 0.0 * t)
    iq = (env * carrier).astype(np.complex64)
    if noise_sigma > 0:
        rng = np.random.default_rng(seed)
        iq = iq + (rng.normal(0, noise_sigma, n)
                   + 1j * rng.normal(0, noise_sigma, n)).astype(np.complex64)
    return iq, bits


def awgn(rng, n, power):
    """Complex white Gaussian noise of total power `power`, drawn from rng
    (the caller's generator, so a test controls the sequence)."""
    return np.sqrt(power / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


def level_db(x, f, fs):
    """Amplitude (dB) of the component of x at frequency f, by projection."""
    n = np.arange(len(x))
    return 20 * np.log10(abs(np.mean(x * np.exp(-2j * np.pi * f * n / fs))) + 1e-30)


def fm_station(sample_rate, n):
    """A broadcast-FM-like carrier: a 500 Hz program tone plus a 19 kHz pilot
    at 75 kHz deviation, unit amplitude, at baseband."""
    t = np.arange(n) / sample_rate
    msg = 0.6 * np.sin(2 * np.pi * 500 * t) + 0.09 * np.sin(2 * np.pi * 19_000 * t)
    return np.exp(2j * np.pi * 75e3 * np.cumsum(msg) / sample_rate)


def bytes_modulate(payload):
    """A stand-in "modulation" for link-layer tests: each payload bit as a
    +-1 symbol. Enough to exercise a transport seam without any DSP."""
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    return (2.0 * bits - 1.0).astype(np.complex64)


def bytes_demodulate(iq):
    """Inverse of bytes_modulate, shaped like find_frames' output."""
    bits = (np.real(iq) > 0).astype(np.uint8)
    if bits.size % 8:
        return []
    return [{"payload": np.packbits(bits).tobytes(), "crc_ok": True}]
