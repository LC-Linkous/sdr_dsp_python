"""Bit-level coding: line codes, differential coding, FEC and scrambling.

Everything here maps bits to bits (uint8 0/1 arrays in and out); the
modulators and demods sit on either side.

* Line codes -- ``manchester_encode`` / ``manchester_decode``: guarantees a
  transition every bit, so a receiver can recover the clock and a DC-blocked
  path loses nothing. Some 433 MHz sensors use it; many cheap remotes use
  pulse-width coding instead, which is decoded from pulse lengths.  
* Differential coding -- ``differential_encode`` / ``differential_decode``:
  information in the CHANGE between bits, so an inverted stream (a BPSK
  carrier loop locked 180 degrees off) decodes the same.
* FEC -- ``hamming74_encode`` / ``hamming74_decode`` (corrects one error
  per 7-bit block); ``conv_encode`` / ``viterbi_decode`` (the K = 7, rate
  1/2 code from deep space, 802.11 and DVB: ~5 dB of coding gain at a BER
  of 1e-5 with soft decisions).
* Scrambling -- ``lfsr_sequence``, ``whiten`` (additive, self-inverse) and
  ``scramble`` / ``descramble`` (multiplicative, self-synchronizing): break
  up long runs of equal bits that starve clock recovery and put spectral
  lines on the air.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from ._validate import bits as _bits, one_of, positive_int


# ---------------------------------------------------------------- line code
def manchester_encode(bits: Any, convention: str = "ieee") -> np.ndarray:
    """Two chips per bit. convention "ieee" (802.3): 0 -> 1,0 and 1 -> 0,1
    (a rising mid-bit edge is a 1). "thomas" (G. E. Thomas): the opposite.
    Returns uint8 chips, twice as many as bits."""
    b = _bits("bits", bits)
    one_of("convention", convention, ("ieee", "thomas"))
    first = (1 - b) if convention == "ieee" else b
    return np.stack([first, 1 - first], axis=1).ravel().astype(np.uint8)


class ManchesterResult(NamedTuple):
    """bits: the decoded bits. invalid: per-bit mask, True where the chip
    pair had no transition (00 or 11): a chip error or lost alignment; the
    bit there is a guess. offset: the chip offset (0 or 1) decoded from."""

    bits: np.ndarray
    invalid: np.ndarray
    offset: int


def manchester_decode(
    bits: Any, convention: str = "ieee", offset: int | None = None
) -> ManchesterResult:
    """Decode Manchester chips (``bits`` holds the chips, 2 per data bit).

    offset: which chip starts a bit pair. None tries both and keeps the one
    with fewer invalid pairs: a chip stream sampled from the air usually
    does not start on a bit boundary, and only the right pairing has a
    transition in every pair.
    """
    c = _bits("bits", bits)
    one_of("convention", convention, ("ieee", "thomas"))
    offs = (0, 1) if offset is None else (int(offset),)
    best: ManchesterResult | None = None
    for o in offs:
        if o not in (0, 1):
            raise ValueError(f"offset must be 0, 1 or None, got {offset!r}")
        pairs = c[o: o + (len(c) - o) // 2 * 2].reshape(-1, 2)
        invalid = pairs[:, 0] == pairs[:, 1]
        first = pairs[:, 0]
        b = (1 - first) if convention == "ieee" else first
        r = ManchesterResult(b.astype(np.uint8), invalid, o)
        if best is None or int(r.invalid.sum()) < int(best.invalid.sum()):
            best = r
    assert best is not None
    return best


# ------------------------------------------------------------ differential
def differential_encode(bits: Any, initial: int = 0) -> np.ndarray:
    """y[n] = y[n-1] XOR x[n], with y[-1] = initial. Same length as bits."""
    b = _bits("bits", bits)
    return (np.bitwise_xor.accumulate(np.r_[np.uint8(initial & 1), b])[1:]).astype(np.uint8)


def differential_decode(bits: Any, initial: int = 0) -> np.ndarray:
    """x[n] = y[n] XOR y[n-1], with y[-1] = initial. Inverse of
    differential_encode, and indifferent to the stream being inverted (only
    the first bit, which depends on ``initial``, changes)."""
    y = _bits("bits", bits)
    prev = np.r_[np.uint8(initial & 1), y[:-1]]
    return (y ^ prev).astype(np.uint8)


# ----------------------------------------------------------------- Hamming
_HP = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=np.uint8)
_HG = np.hstack([np.eye(4, dtype=np.uint8), _HP])                # 4 x 7
_HH = np.hstack([_HP.T, np.eye(3, dtype=np.uint8)])              # 3 x 7
# syndrome (as an int, MSB first) -> position of the single error
_HSYN = {int(4 * _HH[0, i] + 2 * _HH[1, i] + _HH[2, i]): i for i in range(7)}


def hamming74_encode(bits: Any) -> np.ndarray:
    """Hamming(7,4): each 4 data bits -> 7 bits (data then 3 parity),
    correcting any single bit error per block. len(bits) must be a multiple
    of 4."""
    b = _bits("bits", bits)
    if len(b) % 4:
        raise ValueError(f"hamming74_encode needs a multiple of 4 bits, got {len(b)}")
    return ((b.reshape(-1, 4) @ _HG) % 2).ravel().astype(np.uint8)


class FECResult(NamedTuple):
    """bits: decoded data bits. corrected: number of bit errors the decoder
    corrected (Hamming) or the number of received code bits that disagree
    with the re-encoded decision (Viterbi): a channel-error estimate."""

    bits: np.ndarray
    corrected: int


def hamming74_decode(bits: Any) -> FECResult:
    """Decode Hamming(7,4) blocks, correcting one error per block. Two or
    more errors in a block are miscorrected (as with any Hamming code)."""
    c = _bits("bits", bits)
    if len(c) % 7:
        raise ValueError(f"hamming74_decode needs a multiple of 7 bits, got {len(c)}")
    blk = c.reshape(-1, 7).copy()
    syn = (blk @ _HH.T) % 2
    s = 4 * syn[:, 0] + 2 * syn[:, 1] + syn[:, 2]
    bad = np.nonzero(s)[0]
    for i in bad:
        blk[i, _HSYN[int(s[i])]] ^= 1
    return FECResult(blk[:, :4].ravel().astype(np.uint8), int(len(bad)))


# ----------------------------------------------- convolutional + Viterbi
def _check_code(polys: Any, k: int) -> tuple[tuple[int, ...], int]:
    k = positive_int("constraint_length", k, minimum=2)
    if k > 16:
        raise ValueError(f"constraint_length must be <= 16, got {k}")
    g = tuple(int(p) for p in polys)
    if len(g) < 2 or any(p <= 0 or p >= (1 << k) for p in g):
        raise ValueError("polys must be >= 2 generators, each < 2**constraint_length, "
                         f"got {polys!r}")
    return g, k


def _parity(x: np.ndarray) -> np.ndarray:
    x = x.copy()
    p = np.zeros_like(x)
    while np.any(x):
        p ^= x & 1
        x >>= 1
    return p


def conv_encode(
    bits: Any, polys: Any = (0o171, 0o133), constraint_length: int = 7,
    terminate: bool = True,
) -> np.ndarray:
    """Convolutional encoder. Rate 1/len(polys); outputs are interleaved
    (g0, g1, ... per input bit). Generators in the usual octal convention:
    the MSB taps the current input. The default is the K = 7 (171, 133)
    code. terminate=True appends K-1 zeros so the trellis ends in state 0
    (``viterbi_decode(..., terminated=True)``)."""
    b = _bits("bits", bits)
    g, k = _check_code(polys, constraint_length)
    if terminate:
        b = np.r_[b, np.zeros(k - 1, dtype=np.uint8)]
    # register value at each step: current bit at bit k-1, the previous k-1
    # inputs below it (most recent highest)
    reg = np.zeros(len(b), dtype=np.int64)
    for j in range(k):
        sh = np.r_[np.zeros(j, dtype=np.int64), b[: len(b) - j].astype(np.int64)]
        reg |= sh << (k - 1 - j)
    out = np.stack([_parity(reg & p) for p in g], axis=1)
    return out.ravel().astype(np.uint8)


def viterbi_decode(
    symbols: Any, polys: Any = (0o171, 0o133), constraint_length: int = 7,
    terminated: bool = True,
) -> FECResult:
    """Maximum-likelihood decoding of ``conv_encode``'s output.

    symbols: hard bits (uint8/bool 0/1) or soft values (float: > 0 means a 1
    is more likely, larger = surer -- e.g. bpsk_demod's soft output, or
    received BPSK amplitudes). Soft decisions are worth ~2 dB over hard.
    terminated: the encoder appended K-1 zero bits (they are removed).
    """
    s = np.asarray(symbols)
    g, k = _check_code(polys, constraint_length)
    r = len(g)
    if s.size % r:
        raise ValueError(f"need a multiple of {r} code symbols, got {s.size}")
    if s.dtype.kind in "biu":
        hard = _bits("symbols", s)
        y = hard.astype(np.float64) * 2 - 1
    else:
        y = s.astype(np.float64)
    y = y.reshape(-1, r)
    nst = 1 << (k - 1)
    ns = np.arange(nst)
    full = (ns[:, None] << 1) | np.array([0, 1])[None, :]        # (nst, 2)
    prev = full & (nst - 1)
    outs = np.stack([_parity(full & p) for p in g], axis=-1) * 2 - 1   # (nst, 2, r)
    nsteps = len(y)
    pm = np.full(nst, -np.inf)
    pm[0] = 0.0
    dec = np.zeros((nsteps, nst), dtype=np.uint8)
    for t in range(nsteps):
        bm = outs @ y[t]                                           # (nst, 2)
        cand = pm[prev] + bm
        ch = np.argmax(cand, axis=1)
        dec[t] = ch
        pm = cand[ns, ch]
        pm -= pm.max()
    state = 0 if terminated else int(np.argmax(pm))
    bits = np.zeros(nsteps, dtype=np.uint8)
    for t in range(nsteps - 1, -1, -1):
        bits[t] = state >> (k - 2)
        state = ((state << 1) | int(dec[t, state])) & (nst - 1)
    data = bits[: nsteps - (k - 1)] if terminated else bits
    re = conv_encode(data, g, k, terminate=terminated).reshape(-1, r)
    rx_hard = (y > 0).astype(np.uint8)
    disagree = int(np.count_nonzero(re[: len(rx_hard)] != rx_hard[: len(re)]))
    return FECResult(data.astype(np.uint8), disagree)


# ------------------------------------------------------------- scrambling
def _taps(taps: Any) -> tuple[int, ...]:
    t = tuple(sorted({int(x) for x in taps}, reverse=True))
    if not t or t[-1] < 1:
        raise ValueError("taps must be positive delays, e.g. (7, 4) for x^7 + x^4 + 1, "
                         f"got {taps!r}")
    return t


def _seed(seed: Any, m: int) -> list[int]:
    if seed is None:
        return [1] * m
    s = [int(x) & 1 for x in np.atleast_1d(seed)]
    if len(s) != m:
        raise ValueError(f"seed must have {m} bits (the polynomial degree), got {len(s)}")
    if not any(s):
        raise ValueError("an all-zero seed never leaves the zero state")
    return s


def lfsr_sequence(length: int, taps: Any = (7, 4), seed: Any = None) -> np.ndarray:
    """Maximal-length (PN) bit sequence from a Fibonacci LFSR.

    taps: the polynomial's exponents, e.g. (7, 4) for x^7 + x^4 + 1 (the
    802.11 scrambler, period 127). seed: the m register bits, most recent
    first (default all ones). Each output bit is the XOR of the register
    bits at the tap delays, and is shifted in.
    """
    n = positive_int("length", length, minimum=0)
    t = _taps(taps)
    reg = _seed(seed, t[0])
    out = np.empty(n, dtype=np.uint8)
    for i in range(n):
        fb = 0
        for d in t:
            fb ^= reg[d - 1]
        out[i] = fb
        reg = [fb] + reg[:-1]
    return out


def whiten(bits: Any, taps: Any = (7, 4), seed: Any = None) -> np.ndarray:
    """Additive scrambling: bits XOR lfsr_sequence. Applying it twice with
    the same taps and seed restores the bits. Both ends must start the LFSR
    at the same point (a frame boundary)."""
    b = _bits("bits", bits)
    return (b ^ lfsr_sequence(len(b), taps, seed)).astype(np.uint8)


def scramble(bits: Any, taps: Any = (7, 4), seed: Any = None) -> np.ndarray:
    """Multiplicative (self-synchronizing) scrambler:
    y[n] = x[n] XOR y[n - d1] XOR y[n - d2] ... The receiver's
    ``descramble`` needs no alignment: after m correct bits it is in step.
    A channel bit error is multiplied (one error becomes 1 + len(taps))."""
    b = _bits("bits", bits)
    t = _taps(taps)
    reg = _seed(seed, t[0])
    out = np.empty(len(b), dtype=np.uint8)
    for i, x in enumerate(b):
        y = int(x)
        for d in t:
            y ^= reg[d - 1]
        out[i] = y
        reg = [y] + reg[:-1]
    return out


def descramble(bits: Any, taps: Any = (7, 4), seed: Any = None) -> np.ndarray:
    """Inverse of ``scramble``: x[n] = y[n] XOR y[n - d1] XOR ... A wrong
    seed only corrupts the first m (= max tap) bits."""
    y = _bits("bits", bits)
    t = _taps(taps)
    reg = _seed(seed, t[0])
    out = np.empty(len(y), dtype=np.uint8)
    for i, v in enumerate(y):
        x = int(v)
        for d in t:
            x ^= reg[d - 1]
        out[i] = x
        reg = [int(v)] + reg[:-1]
    return out
