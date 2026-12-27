"""Modulators: the transmit-side inverses of the demods.

Turn messages, bits, and symbols into IQ ready to transmit. Each modulator is
the inverse of a demod in core/demod/, and is tested by round-tripping:
demod(modulate(x)) == x. Mirrors the structure of the demod package.
"""

from .analog import fm_modulate, am_modulate, ssb_modulate, cw_encode
from .digital import (ook_modulate, fsk_modulate, bpsk_modulate,
                      qpsk_modulate, psk8_modulate, qam16_modulate,
                      dbpsk_modulate, dqpsk_modulate, nask_modulate,
                      fsk_modulate_nlevel, gfsk_modulate, msk_modulate)
from .shaping import rrc_taps, upsample, pulse_shape, gaussian_taps

__all__ = [
    "fm_modulate", "am_modulate", "ssb_modulate", "cw_encode",
    "ook_modulate", "fsk_modulate", "bpsk_modulate", "qpsk_modulate",
    "psk8_modulate", "qam16_modulate", "dbpsk_modulate", "dqpsk_modulate",
    "nask_modulate", "fsk_modulate_nlevel", "gfsk_modulate", "msk_modulate",
    "rrc_taps", "upsample", "pulse_shape", "gaussian_taps",
]
