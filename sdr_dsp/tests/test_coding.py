"""Line codes, block codes and the convolutional code: each round-trips, and
each FEC corrects what its theory says it can (Hamming: one error per block;
Viterbi: within the K=7 union bound). Also whitening and scrambling."""

import sdr_dsp as S
import numpy as np
import pytest


# ---------------------------------------------------------------- coding
def test_line_and_differential_codes_round_trip():
    rng = np.random.default_rng(8)
    b = rng.integers(0, 2, 999).astype(np.uint8)
    for conv in ("ieee", "thomas"):
        chips = S.manchester_encode(b, conv)
        assert len(chips) == 2 * len(b) and np.all(chips[::2] != chips[1::2])
        d = S.manchester_decode(np.r_[0, chips], conv)       # off by one chip
        assert d.offset == 1 and np.array_equal(d.bits, b) and not d.invalid.any()
    assert list(S.manchester_encode([0, 1])) == [1, 0, 0, 1]   # 802.3
    e = S.differential_encode(b)
    assert np.array_equal(S.differential_decode(e), b)
    assert np.array_equal(S.differential_decode(1 - e)[1:], b[1:])  # inversion-proof


def test_hamming_corrects_one_error_per_block():
    rng = np.random.default_rng(9)
    b = rng.integers(0, 2, 400).astype(np.uint8)
    c = S.hamming74_encode(b)
    pos = rng.integers(0, 7, len(c) // 7) + 7 * np.arange(len(c) // 7)
    c[pos] ^= 1
    r = S.hamming74_decode(c)
    assert np.array_equal(r.bits, b) and r.corrected == 100


# information weight spectrum of the K=7 (171, 133) code: beta_d for the
# free distance 10 and the next terms (Proakis, Digital Communications,
# Table 8.2-1; Odenwalder 1970)
_K7_BETA = {10: 36, 12: 211, 14: 1404, 16: 11633}


def _q(x):
    from scipy.special import erfc
    return 0.5 * erfc(x / np.sqrt(2))


def test_viterbi_soft_decoding_meets_the_union_bound():
    """Soft-decision ML decoding: Pb <= sum_d beta_d Q(sqrt(2 d R Eb/N0)),
    tight at this SNR (1.7e-5 at 4 dB). A decoder that is not maximum
    likelihood, or that throws away the soft information, is far above it
    (hard decisions measure ~4e-3 here)."""
    rng = np.random.default_rng(10)
    g = 10 ** 0.4
    bound = sum(v * _q(np.sqrt(2 * d * 0.5 * g)) for d, v in _K7_BETA.items())
    b = rng.integers(0, 2, 200_000).astype(np.uint8)
    c = S.conv_encode(b)
    assert len(c) == 2 * (len(b) + 6)
    y = (2.0 * c - 1) + np.sqrt(1.0 / g) * rng.standard_normal(len(c))   # Es=1, Eb=2Es
    errors = int(np.count_nonzero(S.viterbi_decode(y).bits != b))
    # Poisson: expect ~3.5 errors at the bound; 12 or more is p < 1e-3
    assert errors <= 12, (errors, bound * len(b))
    assert np.array_equal(S.viterbi_decode(c).bits, b)       # error-free channel


def test_viterbi_hard_decoding_is_within_its_union_bound():
    from math import comb
    rng = np.random.default_rng(22)
    g = 10 ** 0.5                                            # 5 dB
    p = float(_q(np.sqrt(2 * 0.5 * g)))                      # code-bit error rate

    def pd(d):
        s = sum(comb(d, k) * p ** k * (1 - p) ** (d - k) for k in range(d // 2 + 1, d + 1))
        return s + (0.5 * comb(d, d // 2) * (p * (1 - p)) ** (d // 2) if d % 2 == 0 else 0)
    bound = sum(v * pd(d) for d, v in _K7_BETA.items())
    b = rng.integers(0, 2, 100_000).astype(np.uint8)
    c = S.conv_encode(b)
    y = (2.0 * c - 1) + np.sqrt(1.0 / g) * rng.standard_normal(len(c))
    hard = float(np.mean(S.viterbi_decode((y > 0).astype(np.uint8)).bits != b))
    assert hard <= bound, (hard, bound)
    assert hard < 0.2 * p                                    # it does correct


def test_802_11_scrambler_sequence_and_scramblers():
    seq = "".join(map(str, S.lfsr_sequence(32)))
    assert seq == "00001110111100101100100100000010"
    assert np.array_equal(S.lfsr_sequence(127), S.lfsr_sequence(254)[127:])
    rng = np.random.default_rng(11)
    b = rng.integers(0, 2, 500).astype(np.uint8)
    assert np.array_equal(S.whiten(S.whiten(b)), b)
    s = S.scramble(b)
    assert np.array_equal(S.descramble(s), b)
    wrong = S.descramble(s, seed=[1, 0, 1, 0, 1, 0, 1])
    assert np.array_equal(wrong[7:], b[7:])                  # self-synchronizing
    with pytest.raises(ValueError, match="all-zero"):
        S.lfsr_sequence(10, seed=[0] * 7)


# --- mutation audit: paths of the coders no test exercised ------------------
def test_unterminated_viterbi_decodes_and_counts_corrections():
    rng = np.random.default_rng(30)
    b = rng.integers(0, 2, 3000).astype(np.uint8)
    c = S.conv_encode(b, terminate=False)
    assert len(c) == 2 * len(b)
    flip = rng.choice(len(c) - 200, 40, replace=False) + 50   # sparse: all correctable
    rx = c.copy()
    rx[flip] ^= 1
    r = S.viterbi_decode(rx, terminated=False)
    # the last ~5 constraint lengths of an unterminated trellis are unprotected;
    # everything before them decodes exactly
    assert np.array_equal(r.bits[:-35], b[:-35])
    assert len(r.bits) == len(b)
    # maximum likelihood on an error-free stream returns EVERY bit, the
    # unprotected tail included (traceback starts from the best end state)
    assert np.array_equal(S.viterbi_decode(c, terminated=False).bits, b)
    t = S.viterbi_decode(np.where(S.conv_encode(b) == 1, 1, 0).astype(np.uint8) ^
                         np.isin(np.arange(2 * len(b) + 12), flip).astype(np.uint8))
    assert np.array_equal(t.bits, b) and t.corrected == len(flip)   # every flip found


def test_manchester_finds_either_chip_offset():
    b = np.random.default_rng(31).integers(0, 2, 101).astype(np.uint8)
    chips = S.manchester_encode(b)
    for pre, off in ((np.zeros(0, np.uint8), 0), (np.array([1], np.uint8), 1)):
        d = S.manchester_decode(np.r_[pre, chips])
        assert d.offset == off and np.array_equal(d.bits, b)
    bad = chips.copy()
    bad[10] = bad[11]                                       # one pair with no transition
    d = S.manchester_decode(bad, offset=0)
    assert np.flatnonzero(d.invalid).tolist() == [5]


def test_differential_coding_initial_state():
    b = np.array([1, 0, 0, 1, 1], np.uint8)
    assert S.differential_encode(b, initial=1).tolist() == [0, 0, 0, 1, 0]
    enc = S.differential_encode(b, initial=1)
    assert S.differential_decode(enc, initial=1).tolist() == b.tolist()


def test_block_code_lengths_are_validated():
    with pytest.raises(ValueError, match="multiple of 4"):
        S.hamming74_encode(np.ones(5, np.uint8))
    with pytest.raises(ValueError, match="multiple of 7"):
        S.hamming74_decode(np.ones(8, np.uint8))
    assert S.lfsr_sequence(0).size == 0
