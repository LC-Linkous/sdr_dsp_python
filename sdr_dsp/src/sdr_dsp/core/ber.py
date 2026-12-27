"""Bit error rate: measuring it, and what theory says it should be.

``bit_error_rate`` compares received bits against the transmitted ones (and
can find the alignment). ``ber_theory`` gives the AWGN reference curve for
each modulation the library demodulates; tests/test_ber_theory.py holds
every demod to within 0.5 dB of these (1 dB for the discriminator FSK and
the full receive chain).
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

import numpy as np
from scipy.special import erfc, i0e
from scipy.stats import ncx2

from ._validate import bits as _bits, one_of


class BERResult(NamedTuple):
    """ber: errors / bits. errors, bits: the counts. shift: received-stream
    offset that gave the best alignment (rx[shift + i] compared with tx[i]).
    inverted: True when the best match was the complement (a 180-degree
    phase ambiguity); errors then counts against the complement."""

    ber: float
    errors: int
    bits: int
    shift: int
    inverted: bool


def bit_error_rate(
    bits: Any, received: Any, max_shift: int = 0, allow_inversion: bool = False
) -> BERResult:
    """Count bit errors between transmitted ``bits`` and ``received``.

    max_shift:       also try offsets of the received stream from -max_shift
                     to +max_shift and report the best (a demod that drops or
                     adds a few start-up symbols). 0 compares as given.
    allow_inversion: also try the complemented received bits (BPSK/Costas
                     phase ambiguity).
    Only the overlap is counted; with a shift that is fewer than len(bits).
    """
    tx = _bits("bits", bits)
    rx = _bits("received", received)
    best: tuple[float, int, int, int, bool] | None = None
    for sh in range(-int(max_shift), int(max_shift) + 1):
        a = rx[max(sh, 0):]
        b = tx[max(-sh, 0):]
        n = min(len(a), len(b))
        if n == 0:
            continue
        diff = int(np.count_nonzero(a[:n] != b[:n]))
        cands = [(diff, False)] + ([(n - diff, True)] if allow_inversion else [])
        for e, inv in cands:
            cand = (e / n, e, n, sh, inv)
            if best is None or cand[0] < best[0]:
                best = cand
    if best is None:
        return BERResult(float("nan"), 0, 0, 0, False)
    return BERResult(*best)


def _q(x: Any) -> Any:
    return 0.5 * erfc(np.asarray(x, dtype=np.float64) / np.sqrt(2))


def _ook(g: float) -> float:
    a = np.sqrt(4 * g)
    ts = np.linspace(0.02, max(a, 0.05), 600)
    return float(np.min(0.5 * (np.exp(-ts ** 2 / 2) + 1 - ncx2.sf(ts ** 2, 2, a ** 2))))


def _dqpsk(g: Any) -> Any:
    a = np.sqrt(2 * g * (1 - 1 / np.sqrt(2)))
    b = np.sqrt(2 * g * (1 + 1 / np.sqrt(2)))
    return ncx2.sf(b ** 2, 2, a ** 2) - 0.5 * i0e(a * b) * np.exp(-(a - b) ** 2 / 2)


_THEORY: dict[str, Callable[[Any], Any]] = {
    "bpsk": lambda g: _q(np.sqrt(2 * g)),
    "qpsk": lambda g: _q(np.sqrt(2 * g)),
    "8psk": lambda g: 2 / 3 * _q(np.sqrt(6 * g) * np.sin(np.pi / 8)),
    "16qam": lambda g: 0.75 * _q(np.sqrt(0.8 * g)),
    "dbpsk": lambda g: 0.5 * np.exp(-g),
    "dqpsk": _dqpsk,
    "fsk_coherent": lambda g: _q(np.sqrt(g)),
    "fsk_noncoherent": lambda g: 0.5 * np.exp(-g / 2),
    "ook_noncoherent": np.vectorize(_ook),
}


def ber_theory(modulation: str, ebn0_db: Any) -> np.ndarray:
    """Theoretical AWGN bit error rate at ``ebn0_db`` (scalar or array).

    modulation: "bpsk", "qpsk" (Gray), "8psk" (Gray, nearest-neighbour
    approximation, tight above ~4 dB), "16qam" (Gray, same approximation),
    "dbpsk", "dqpsk" (Gray, exact), "fsk_coherent", "fsk_noncoherent"
    (orthogonal binary FSK), "ook_noncoherent" (envelope detection at the
    optimum threshold; Eb is the AVERAGE energy per bit).
    Returns float64 with the shape of ebn0_db.
    """
    one_of("modulation", modulation, tuple(_THEORY))
    g = 10.0 ** (np.asarray(ebn0_db, dtype=np.float64) / 10.0)
    return np.asarray(_THEORY[modulation](g), dtype=np.float64)
