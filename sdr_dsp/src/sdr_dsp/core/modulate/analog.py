"""Analog modulators: the transmit-side inverses of the analog demods.

Each turns a real message signal into complex IQ ready to transmit. They are the
mathematical inverses of the demods in core/demod/analog.py, which is also how
they're tested: demod(modulate(msg)) recovers msg.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from .. import _validate as _v
from ..util import analytic_signal


def fm_modulate(message: Any, sample_rate: float, deviation_hz: float) -> np.ndarray:
    """FM-modulate a real message into IQ. Inverse of fm_demod. OUR code.

    Frequency modulation encodes the message in the carrier's instantaneous
    frequency: the IQ phase is the running integral of the message, scaled by
    the deviation. fm_demod recovers it by differentiating the phase.

    message:      real-valued message, expected roughly in [-1, 1].
    sample_rate:  sample rate in Hz.
    deviation_hz: peak frequency deviation (must match the demod's deviation_hz).

    Returns unit-magnitude complex64 IQ (FM is constant-envelope).
    """
    _v.positive("sample_rate", sample_rate)
    m = np.asarray(message, dtype=np.float64)
    # phase is 2*pi*deviation * integral(message) / fs
    phase = 2 * np.pi * deviation_hz * np.cumsum(m) / float(sample_rate)
    return np.exp(1j * phase).astype(np.complex64)


def am_modulate(message: Any, modulation_index: float = 0.5) -> np.ndarray:
    """AM-modulate a real message into IQ. Inverse of am_demod. OUR code.

    Amplitude modulation rides the message on the carrier envelope:
    (1 + k*m) carrier. am_demod recovers it with an envelope detector. Keep
    modulation_index <= 1 to avoid over-modulation (envelope going negative,
    which the envelope detector can't undo).

    message:          real message, roughly [-1, 1].
    modulation_index: depth k of modulation (0..1). >1 over-modulates.

    Returns complex64 IQ with the message in its magnitude.
    """
    m = np.asarray(message, dtype=np.float64)
    envelope = 1.0 + float(modulation_index) * m
    return envelope.astype(np.complex64)   # baseband carrier = constant 1


def ssb_modulate(message: Any, sideband: str = "usb") -> np.ndarray:
    """SSB-modulate a real message into IQ. Inverse of ssb_demod. OUR code.

    Single-sideband keeps one sideband of the message's analytic signal and
    suppresses the carrier and the other sideband. We build the analytic signal
    (positive frequencies only) for USB; conjugate for LSB. ssb_demod recovers
    the real message by selecting the matching sideband.

    message:  real message.
    sideband: "usb" (upper) or "lsb" (lower).

    Returns complex64 IQ -- the single-sideband analytic signal.
    """
    _v.one_of("sideband", sideband, ("usb", "lsb"))
    m = np.asarray(message, dtype=np.float64)
    if len(m) == 0:
        return np.zeros(0, dtype=np.complex64)
    analytic = analytic_signal(m)
    iq = analytic.astype(np.complex64)
    if sideband == "lsb":
        iq = np.conj(iq)
    return iq.astype(np.complex64)


def cw_encode(text: str, samples_per_symbol: int) -> np.ndarray:
    """Key a text message as Morse (CW): the on/off stream. Inverse of cw_decode.

    Standard (PARIS) timing, in units of one dit: dit 1 on, dah 3 on, 1 off
    inside a character, 3 off between characters, 7 off between words. The
    result is a uint8 0/1 array with samples_per_symbol samples per unit,
    starting with the first dit or dah and ending with the last; add silence
    around it as needed. Speed: a dit of 1.2 / wpm seconds is wpm words per
    minute, so samples_per_symbol = sample_rate * 1.2 / wpm.

    To transmit: multiply a carrier by it (CW, for an SSB/CW receiver), or
    multiply an audio tone by it and fm_modulate that (MCW, which an FM
    receiver hears as a keyed tone).

    text: letters, digits and the punctuation cw_decode knows (. , ? / ! + =),
          case-insensitive; any run of whitespace is one word gap. Anything
          else raises ValueError naming the character.
    """
    from ..demod.analog import _MORSE
    spb = _v.positive_int("samples_per_symbol", samples_per_symbol)
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    code = {char: symbols for symbols, char in _MORSE.items()}
    units: list[int] = []
    for w, word in enumerate(text.upper().split()):
        if w:
            units += [0] * 7                       # word gap
        for c, char in enumerate(word):
            if char not in code:
                raise ValueError(f"text has no Morse code for {char!r}")
            if c:
                units += [0] * 3                   # character gap
            for s, mark in enumerate(code[char]):
                if s:
                    units += [0]                   # gap inside the character
                units += [1] * (1 if mark == "." else 3)
    return np.repeat(np.array(units, dtype=np.uint8), spb)
