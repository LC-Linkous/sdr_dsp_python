"""Streaming stages must reproduce the whole-record core functions.

The contract for every class in ``sdr_dsp.stream.stages``: feed a signal
through it in blocks -- awkward, uneven block sizes included -- concatenate
the outputs, and get the same samples ``sdr_dsp.core`` produces on the whole
record. The core function is the oracle; the stage only carries state.
"""

import numpy as np
import pytest

from sdr_dsp.core import (design_lowpass, fir_apply, frequency_shift, fm_demod,
                          resample_poly, deemphasis)
from sdr_dsp.stream.stages import (StreamingFIR, StreamingDecimator,
                                   StreamingMixer, StreamingFMDemod,
                                   StreamingResampler, StreamingDeemphasis)
from sdr_dsp.stream import Pipeline
from sdr_dsp.sources import ArraySource
from helpers.signals import tone
from sdr_dsp.stream.stages import _roll_tail
import sdr_dsp as S

FS = 200_000.0

# uneven, non-divisible block sizes, including a tiny one, to exercise the
# bookkeeping rather than the happy path of equal blocks
SIZES = [1000, 777, 3, 2048, 1, 4999, 1500]


def _blocks(x, sizes=SIZES):
    out, pos = [], 0
    while pos < len(x):
        for s in sizes:
            out.append(x[pos:pos + s])
            pos += s
            if pos >= len(x):
                break
    return [b for b in out if b.size]


def _run(stage, x, sizes=SIZES, flush=False):
    parts = [stage(b) for b in _blocks(x, sizes)]
    if flush:
        parts.append(stage.flush())
    return np.concatenate(parts)


@pytest.fixture
def fm_iq():
    rng = np.random.default_rng(7)
    n = 20_000
    t = np.arange(n) / FS
    msg = np.sin(2 * np.pi * 1000 * t) + 0.3 * np.sin(2 * np.pi * 3700 * t)
    iq = np.exp(1j * 2 * np.pi * 20e3 * np.cumsum(msg) / FS)
    iq = iq + 0.01 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return iq.astype(np.complex64)


# --- FIR ------------------------------------------------------------------

def test_streaming_fir_matches_whole_record_complex(fm_iq):
    taps = design_lowpass(FS, 30e3, num_taps=129)
    ref = fir_apply(fm_iq, taps)
    got = _run(StreamingFIR(taps), fm_iq)
    assert got.shape == ref.shape
    np.testing.assert_allclose(got, ref, rtol=0, atol=2e-6)


def test_streaming_fir_matches_whole_record_real():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(12_345)
    taps = design_lowpass(48e3, 5e3, num_taps=101)
    np.testing.assert_allclose(_run(StreamingFIR(taps), x), fir_apply(x, taps),
                               atol=1e-12)


def test_streaming_fir_blocks_shorter_than_filter(fm_iq):
    taps = design_lowpass(FS, 30e3, num_taps=257)
    got = _run(StreamingFIR(taps), fm_iq, sizes=[5, 17, 40])
    np.testing.assert_allclose(got, fir_apply(fm_iq, taps), atol=2e-6)


def test_streaming_fir_carries_history_across_a_dtype_change(fm_iq):
    # a source that hands over complex64 then complex128 is a caller-side
    # event, not a new stream; the delay line used to be silently ZEROED on
    # the dtype change, which put a filter-length click at the switch
    taps = design_lowpass(FS, 30e3, num_taps=129)
    ref = fir_apply(fm_iq, taps)
    stage = StreamingFIR(taps)
    a = stage(fm_iq[:5000].astype(np.complex64))
    b = stage(fm_iq[5000:].astype(np.complex128))
    got = np.concatenate([a, b])
    np.testing.assert_allclose(got, ref, rtol=0, atol=2e-6)
    # complex -> real would have to discard the imaginary history: refuse
    with pytest.raises(TypeError, match="complex to real"):
        stage(np.ones(10, dtype=np.float64))
    stage.reset()
    stage(np.ones(10, dtype=np.float64))     # fine after an explicit reset


def test_stateless_fir_per_block_is_actually_wrong(fm_iq):
    """The reason the stage exists: the naive pattern fails this same check."""
    taps = design_lowpass(FS, 30e3, num_taps=129)
    naive = np.concatenate([fir_apply(b, taps) for b in _blocks(fm_iq)])
    assert not np.allclose(naive, fir_apply(fm_iq, taps), atol=1e-3)


# --- decimator ------------------------------------------------------------

@pytest.mark.parametrize("factor", [2, 5, 8, 13])
def test_streaming_decimator_keeps_the_grid(factor):
    x = np.arange(30_001, dtype=np.float64)
    got = _run(StreamingDecimator(factor), x)
    np.testing.assert_array_equal(got, x[::factor])


def test_streaming_decimator_survives_blocks_smaller_than_factor():
    x = np.arange(500, dtype=np.float64)
    got = _run(StreamingDecimator(8), x, sizes=[1, 2, 3, 5, 7])
    np.testing.assert_array_equal(got, x[::8])


# --- mixer ----------------------------------------------------------------

def test_streaming_mixer_is_phase_continuous(fm_iq):
    ref = frequency_shift(fm_iq, FS, -37_500.0)
    got = _run(StreamingMixer(FS, -37_500.0), fm_iq)
    np.testing.assert_allclose(got, ref, atol=5e-6)


def test_naive_mixer_per_block_has_phase_steps(fm_iq):
    ref = frequency_shift(fm_iq, FS, -37_500.0)
    naive = np.concatenate([frequency_shift(b, FS, -37_500.0)
                            for b in _blocks(fm_iq)])
    assert not np.allclose(naive, ref, atol=1e-3)


# --- FM demod -------------------------------------------------------------

def test_streaming_fm_demod_matches_whole_record(fm_iq):
    ref = fm_demod(fm_iq, FS, 20e3)
    got = _run(StreamingFMDemod(FS, 20e3), fm_iq)
    assert got.shape == ref.shape        # whole record is one shorter than input
    np.testing.assert_allclose(got, ref, atol=1e-9)


def test_streaming_fm_demod_raw_radians(fm_iq):
    np.testing.assert_allclose(_run(StreamingFMDemod(), fm_iq), fm_demod(fm_iq),
                               atol=1e-9)


# --- resampler ------------------------------------------------------------

@pytest.mark.parametrize("up,down", [(48_000, 200_000), (3, 2), (1, 4), (24, 125)])
def test_streaming_resampler_matches_whole_record(up, down):
    rng = np.random.default_rng(3)
    x = rng.standard_normal(40_000)
    ref = resample_poly(x, up, down)
    st = StreamingResampler(up, down)
    got = _run(st, x, flush=True)
    assert got.shape == ref.shape
    np.testing.assert_allclose(got, ref, atol=1e-10)


def test_streaming_resampler_complex_input():
    rng = np.random.default_rng(4)
    x = (rng.standard_normal(20_000) + 1j * rng.standard_normal(20_000)).astype(np.complex64)
    ref = resample_poly(x, 1, 5)
    got = _run(StreamingResampler(1, 5), x, flush=True)
    np.testing.assert_allclose(got, ref, atol=1e-5)


def test_streaming_resampler_latency_is_small_and_reported():
    st = StreamingResampler(48_000, 400_000)
    assert 0 < st.latency_samples < 400_000 * 0.01      # under 10 ms of input


def test_streaming_resampler_unity_ratio_passthrough():
    x = np.arange(10.0)
    st = StreamingResampler(4, 4)
    np.testing.assert_array_equal(st(x), x)


# --- de-emphasis ----------------------------------------------------------

def test_streaming_deemphasis_matches_whole_record():
    rng = np.random.default_rng(5)
    x = rng.standard_normal(30_000)
    ref = deemphasis(x, 48_000, tau_us=75.0)
    got = _run(StreamingDeemphasis(48_000, tau_us=75.0), x)
    np.testing.assert_allclose(got, ref, atol=1e-12)


def test_streaming_deemphasis_other_tau():
    rng = np.random.default_rng(6)
    x = rng.standard_normal(5_000)
    np.testing.assert_allclose(_run(StreamingDeemphasis(44_100, tau_us=50.0), x),
                               deemphasis(x, 44_100, tau_us=50.0), atol=1e-12)


# --- reset + pipeline integration -----------------------------------------

def test_reset_forgets_history(fm_iq):
    taps = design_lowpass(FS, 30e3, num_taps=65)
    st = StreamingFIR(taps)
    st(fm_iq[:5000])
    st.reset()
    np.testing.assert_allclose(st(fm_iq[:3000]), fir_apply(fm_iq[:3000], taps),
                               atol=2e-6)


def test_full_fm_chain_in_a_pipeline_matches_whole_record(fm_iq):
    """The recommended live pattern, end to end: filter -> decimate -> demod
    -> resample, as Pipeline stages, equals the same chain on the whole record."""
    dec = 4
    taps = design_lowpass(FS, 30e3, num_taps=101)
    inter = FS / dec

    whole = fir_apply(fm_iq, taps)[::dec]
    whole = fm_demod(whole, inter, 20e3)
    whole = resample_poly(whole, 48_000, int(inter))

    rs = StreamingResampler(48_000, int(inter))
    pipe = (Pipeline(ArraySource(fm_iq, FS, block_size=3333))
            .add(StreamingFIR(taps), "channel")
            .add(StreamingDecimator(dec), "decimate")
            .add(StreamingFMDemod(inter, 20e3), "fm_demod")
            .add(rs, "audio"))
    out = [b for b in pipe.run() if b.size]
    out.append(rs.flush())
    got = np.concatenate(out)
    assert got.shape == whole.shape
    np.testing.assert_allclose(got, whole, atol=1e-5)


# ---------------------------------------------------------------------------
# StreamingPSD
# ---------------------------------------------------------------------------

def _noisy_tone(n, fs=1e6, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    noise = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    x = np.exp(2j * np.pi * 123_456.0 * t) + 0.05 * noise
    return x.astype(np.complex64)


@pytest.mark.parametrize("block_sizes", [[777], [1], [4096], [3, 1000, 64, 9999]])
def test_streaming_psd_equals_psd_on_the_same_samples(block_sizes):
    from sdr_dsp.core import psd
    from sdr_dsp.stream import StreamingPSD
    fs, nfft, avg = 1e6, 1024, 8
    x = _noisy_tone(nfft * avg * 3 + 500, fs)
    stage = StreamingPSD(nfft, avg=avg, sample_rate=fs)
    outs = []
    i = k = 0
    while i < len(x):
        bs = block_sizes[k % len(block_sizes)]
        r = stage(x[i:i + bs])
        if r is not None:
            outs.append(r)
        i += bs
        k += 1
    assert len(outs) == 3 and stage.frames_emitted == 3          # 500 leftover buffered
    for j, out in enumerate(outs):
        _, ref = psd(x[j * nfft * avg:(j + 1) * nfft * avg], fs, nfft=nfft, scaling="dbfs")
        np.testing.assert_array_equal(out, ref)                   # bit-equal, not close
    np.testing.assert_array_equal(stage.freqs, psd(x[:nfft], fs, nfft=nfft)[0])


def test_streaming_psd_reset_scaling_and_validation():
    from sdr_dsp.stream import StreamingPSD
    from sdr_dsp.core import psd
    fs, nfft = 1e6, 256
    x = _noisy_tone(nfft * 2, fs)
    stage = StreamingPSD(nfft, avg=1, sample_rate=fs)
    assert stage(x[:100]) is None
    stage.reset()                                                 # retune: drop the partial frame
    assert stage(x[:nfft - 1]) is None                            # 255 buffered, not 355
    out = stage(x[nfft - 1:nfft])
    np.testing.assert_array_equal(out, psd(x[:nfft], fs, nfft=nfft, scaling="dbfs")[1])
    # density scaling needs a sample rate; dbfs does not
    dens = StreamingPSD(nfft, sample_rate=fs, scaling="density")
    np.testing.assert_array_equal(dens(x[:nfft]), psd(x[:nfft], fs, nfft=nfft)[1])
    with pytest.raises(ValueError, match="sample_rate"):
        StreamingPSD(nfft, scaling="density")
    with pytest.raises(ValueError, match="avg"):
        StreamingPSD(nfft, avg=0)
    rateless = StreamingPSD(nfft)                                 # axis in cycles/sample
    assert rateless.freqs.min() == pytest.approx(-0.5)
    assert -1.5 < rateless(x[:nfft]).max() < 0.1          # 0 dBFS less scalloping


def test_streaming_psd_retune_relabels_axis_and_keeps_buffer():
    from sdr_dsp.stream import StreamingPSD
    fs, nfft = 1e6, 256
    x = _noisy_tone(nfft * 2, fs)
    stage = StreamingPSD(nfft, avg=2, sample_rate=fs, center_freq=100e6)
    assert stage(x[:300]) is None
    old_axis = stage.freqs.copy()
    stage.retune(101e6)                                   # display retune: keep samples
    np.testing.assert_allclose(stage.freqs, old_axis + 1e6)
    assert stage(x[300:]) is not None                     # 300 + 212 = 512 = avg*nfft
    stage.retune(102e6, drop_buffer=True)                 # RF retune: start clean
    assert stage(x[:nfft * 2 - 1]) is None and stage.center_freq == 102e6


def test_streaming_psd_drains_every_complete_frame_per_call():
    # a block larger than avg*nfft must yield ALL the spectra it completes,
    # not one; the buffer never holds a full frame between calls. (A first
    # version emitted one per call and a 64k-block stream leaked ~63k samples
    # per call without bound.)
    from sdr_dsp.stream import StreamingPSD
    from sdr_dsp.core import psd
    x = _noisy_tone(65536 * 3, 1e6)
    stage = StreamingPSD(1024, avg=1, sample_rate=1e6)
    newest = stage(x[:65536])
    assert len(stage.last_batch) == 64 and stage.frames_emitted == 64
    assert stage._buf.size == 0
    np.testing.assert_array_equal(newest, stage.last_batch[-1])
    first_ref = psd(x[:1024], 1e6, nfft=1024, scaling="dbfs")[1]
    np.testing.assert_array_equal(stage.last_batch[0], first_ref)
    assert stage(x[65536:65536 + 100]) is None and stage.last_batch == []
    for _ in range(50):
        stage(x[:65536])
    assert stage._buf.size < 1024


def test_streaming_fir_rejects_bad_taps():
    with pytest.raises(ValueError, match="non-empty 1-D"):
        StreamingFIR([])
    with pytest.raises(ValueError, match="non-empty 1-D"):
        StreamingFIR(np.ones((2, 2)))


def test_streaming_decimator_rejects_factor_below_one():
    with pytest.raises(ValueError, match="factor"):
        StreamingDecimator(0)


def test_streaming_resampler_rejects_nonpositive_ratio():
    with pytest.raises(ValueError, match="up and down"):
        StreamingResampler(0, 2)
    with pytest.raises(ValueError, match="up and down"):
        StreamingResampler(2, 0)


def test_decimator_reset_restarts_phase():
    dec = StreamingDecimator(4)
    x = np.arange(6, dtype=np.complex64)
    dec(x)                                           # consumes 6 -> skip 2 next
    dec.reset()
    out = dec(np.arange(8, dtype=np.complex64))
    assert list(out.real) == [0, 4]                  # starts at 0 again


EMPTY = np.zeros(0, dtype=np.complex64)


def test_mixer_reset_restarts_lo_phase():
    mix = StreamingMixer(1_000_000.0, 100e3)
    block = np.ones(256, dtype=np.complex64)
    first = mix(block)
    mix(block)                                       # advances the LO
    mix.reset()
    again = mix(block)
    assert np.allclose(first, again)
    assert mix(EMPTY).size == 0                      # empty block passes through


def test_fm_demod_reset_drops_carried_sample():
    dem = StreamingFMDemod(deviation_hz=75e3, sample_rate=1_000_000.0)
    dem(tone(10e3, 1_000_000.0, 64))
    dem.reset()
    # after reset the first block has nothing to difference against: a
    # one-sample block yields no output rather than a bogus phase step
    assert dem(tone(10e3, 1_000_000.0, 1)).size == 0
    assert dem(tone(10e3, 1_000_000.0, 1)).size == 1             # now primed


def test_deemphasis_reset_and_empty_block():
    de = StreamingDeemphasis(1_000_000.0)
    step = np.ones(32)
    a = de(step)
    de(step)
    de.reset()
    b = de(step)
    assert np.allclose(a, b)
    assert de(np.zeros(0)).size == 0


def test_resampler_reset_matches_fresh_instance():
    r1 = StreamingResampler(3, 2)
    r2 = StreamingResampler(3, 2)
    x = tone(20e3, 1_000_000.0, 600)
    r1(x)
    r1.reset()
    assert np.allclose(r1(x), r2(x))


def test_resampler_flush_pass_through_and_untouched():
    # 1:1 is a pass-through with no filter -- flush has nothing to add
    r = StreamingResampler(2, 2)
    assert r.flush().size == 0
    # never fed: nothing buffered either
    assert StreamingResampler(3, 2).flush().size == 0


def test_roll_tail_zero_length_history():
    tail = np.zeros(0, dtype=np.complex64)
    assert _roll_tail(tail, np.ones(4, dtype=np.complex64)) is tail


def test_streaming_stages_validate_like_their_functions():
    with pytest.raises(TypeError, match="real audio"):
        S.stream.StreamingDeemphasis(48_000)(np.ones(8, np.complex64))
    with pytest.raises(ValueError, match="sample_rate"):
        S.stream.StreamingMixer(0, 1e3)
