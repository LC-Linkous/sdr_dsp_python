# sdr_dsp

[![PyPI version](https://badge.fury.io/py/sdr-dsp.svg)](https://badge.fury.io/py/sdr-dsp)
[![Python versions](https://img.shields.io/pypi/pyversions/sdr-dsp.svg)](https://pypi.org/project/sdr-dsp/)
[![PyPI - Wheel](https://img.shields.io/pypi/wheel/sdr-dsp.svg)](https://pypi.org/project/sdr-dsp/)
[![Downloads](https://static.pepy.tech/badge/sdr-dsp)](https://pepy.tech/project/sdr-dsp)
[![License: GPL v2+](https://img.shields.io/badge/License-GPL_v2%2B-blue.svg)](https://www.gnu.org/licenses/old-licenses/gpl-2.0.en.html)
[![Tests](https://github.com/LC-Linkous/sdr_dsp_python/actions/workflows/tests.yml/badge.svg)](https://github.com/LC-Linkous/sdr_dsp_python/actions/workflows/tests.yml)

A device-agnostic digital signal processing library for software-defined
radio, written in Python. It operates on complex baseband IQ
(`numpy.complex64`) and provides the building blocks to receive, analyze,
demodulate, modulate, frame, and exchange data over a radio link -- RX through
processing to TX.

It is a **library, not a framework**: no GUI, no flowgraph runtime, no
scheduler; you call functions and compose them in plain Python. The core needs
only numpy and scipy and imports no specific radio; device adapters live at
the edges. Developed and tested against a **HackRF One** (through
[hackrfpy](https://pypi.org/project/hackrfpy/)), but the core processes IQ
from any source.

Source, issues, documentation and the 53 example scripts:
[github.com/LC-Linkous/sdr_dsp_python](https://github.com/LC-Linkous/sdr_dsp_python).

## Install

The library depends on **numpy + scipy only**; it installs and runs with no
SDR hardware or device library. The extras are for the example scripts.

```bash
pip install sdr-dsp                      # core
pip install "sdr-dsp[plotting]"          # + matplotlib: analyzer/spectrogram/teaching examples
pip install "sdr-dsp[audio]"             # + sounddevice: live FM playback
pip install "sdr-dsp[examples-hackrf]"   # + hackrfpy: live capture/transmit examples
pip install "sdr-dsp[examples]"          # everything above in one install
```

Python 3.11 to 3.14 on Windows, Linux and macOS. Live capture and transmit
also need the `hackrf-tools` binaries installed at the OS level; nothing else
does.

For a development checkout with the tests, examples and sample data, use
[uv](https://docs.astral.sh/uv/) from the `sdr_dsp/` directory of a clone
(the one with `pyproject.toml`):

```bash
git clone https://github.com/LC-Linkous/sdr_dsp_python
cd sdr_dsp_python/sdr_dsp
uv sync                             # library + test suite + dev tools (editable)
uv sync --extra examples            # or --extra plotting / audio / examples-hackrf
uv run pytest                       # hardware tests are deselected by default
```

## How it fits together

```text
  SOURCES                     sdr_dsp.core                    SINKS
  where IQ comes from         plain functions,                where results go
                              arrays in, arrays out

+----------------------+    +--------------------------+
| FileSource           |    | filter, resample, mix    |    +----------------------+
|   SigMF / ci8 files  |    | spectra, measure         |    | WAV, IQ files, plots |
+----------------------+    +--------------------------+    +----------------------+
| ArraySource          |--->| sync, equalize           |--->
|   numpy arrays       |    | demodulate, modulate     |    +----------------------+
+----------------------+    +--------------------------+    | TXSink -> a radio    |
| your SDR adapter     |    | frame + CRC, FEC         |    +----------------------+
|   (HackRF included)  |    | channel simulator        |
+----------------------+    +--------------------------+
                                 :                :
                                 :                :
              +------------------------+    +------------------------+
              | sdr_dsp.stream         |    | sdr_dsp.link           |
              | Pipeline: the same     |    | ARQ between two        |
              | functions, block by    |    | stations, on framing,  |
              | block, for live data   |    | modulation and a sink  |
              +------------------------+    +------------------------+
```

Every step is a function you call yourself. `sdr_dsp.stream` runs the same
functions block by block for live data, and `sdr_dsp.link` builds an
acknowledged, retransmitting link on top of framing, modulation and a sink.

## Usage

The examples that open `sample_data/fm_2Msps.iq` (a real broadcast FM
capture) run from `sdr_dsp/` in a clone: the recording is in the repository
but not in the `pip` package. The others run anywhere. The comments show what
each one prints.

### Hear a Station

Channel filter, FM demodulation, de-emphasis, and down to audio:

```python
from sdr_dsp import design_lowpass, fir_apply, decimate, fm_demod, deemphasis
from sdr_dsp.io import load_iq
from sdr_dsp.sinks import write_wav

iq, meta = load_iq("sample_data/fm_2Msps.iq")     # real broadcast FM, 103.7 MHz
fs = meta["global"]["core:sample_rate"]          # 2 Msps, station centred at 0 Hz

channel = decimate(fir_apply(iq, design_lowpass(fs, 100e3)), 8)      # 250 kHz
audio = deemphasis(fm_demod(channel, deviation_hz=75e3, sample_rate=fs / 8), fs / 8)
audio = decimate(fir_apply(audio, design_lowpass(fs / 8, 15e3)), 5)  # 50 kHz
write_wav("station.wav", audio, fs / 40)
```

`examples/fm_receiver.py` is the full version, with stereo. Most real captures
are made with the radio tuned slightly off the station, to keep the receiver's
DC spike out of the channel; [`docs/DC_SPIKE.md`](https://github.com/LC-Linkous/sdr_dsp_python/blob/main/docs/DC_SPIKE.md) shows how
to bring the station back to 0 Hz with `tune_to_baseband`.

### Check a Capture Before Decoding It

Most "it decoded nothing" problems are in the recording, not the DSP:

```python
from sdr_dsp.core import capture_health
from sdr_dsp.io import load_iq

iq, meta = load_iq("sample_data/fm_2Msps.iq")
health = capture_health(iq, meta["global"]["core:sample_rate"], channel_bw_hz=200e3)
print(f"peak {health['adc_counts']:.0f} of 128 ADC counts, "
      f"channel {health['channel_excess_db']:+.1f} dB above the noise floor")
# peak 96 of 128 ADC counts, channel +20.9 dB above the noise floor
```

### A Digital Receive Chain

QPSK through a simulated channel with noise, a frequency offset and a timing
offset, then matched filter, timing recovery, carrier recovery and the demod:

```python
import numpy as np
from sdr_dsp import (qpsk_modulate, rrc_taps, fir_apply_centered, apply_channel,
                     symbol_sync, carrier_recovery, qpsk_demod,
                     bit_error_rate, ber_theory)

rng = np.random.default_rng(0)
bits = rng.integers(0, 2, 40_000).astype(np.uint8)
sps = 4                                            # samples per symbol

tx = qpsk_modulate(bits, sps, pulse_shaping=True)  # root-raised-cosine pulses
rx = apply_channel(tx, sample_rate=1e6, snr_db=4.0, cfo_hz=300.0,
                   delay_samples=3, seed=1)        # noise, frequency and timing offset

symbols = symbol_sync(fir_apply_centered(rx, rrc_taps(sps)), sps)   # matched filter + timing
symbols = carrier_recovery(symbols, order=4)                        # Costas loop

# the loop locks to one of four phases; a real link resolves that with a preamble
ber = min((bit_error_rate(bits, qpsk_demod(symbols * 1j ** k).bits, max_shift=8)
           for k in range(4)), key=lambda r: r.ber)
print(f"BER {ber.ber:.1e}, theory {ber_theory('qpsk', 4.0 + 3.0):.1e}")
# BER 1.2e-03, theory 7.7e-04   (Eb/N0 = SNR + 3 dB at 4 samples per symbol)
```

Over the air, add an equalizer (`lms_equalize`, `cma_equalize`) after the
timing loop.

### Send and Receive a Packet

A frame with preamble, sync word, length and CRC, over noisy FSK:

```python
from sdr_dsp import (build_frame, find_frames, fsk_modulate, fsk_demod,
                     add_noise, sample_symbols)

fs, sps, dev = 1e6, 20, 25e3
iq = add_noise(fsk_modulate(build_frame(b"hello, radio"), fs, sps, dev),
               snr_db=6.0, seed=2)
raw = fsk_demod(iq, fs, smooth_samples=sps // 2,
                channel_bw_hz=2 * (dev + fs / sps / 2))    # Carson bandwidth
for frame in find_frames(sample_symbols(raw, sps)):
    print(frame["payload"], "CRC ok" if frame["crc_ok"] else "CRC failed")
# b'hello, radio' CRC ok
```

`examples/two_station_link.py` goes further: two stations exchanging
acknowledged messages, with a dropped frame retransmitted.

### Stream It

The same functions, block by block, with a tap to watch the data go past:

```python
import numpy as np
from sdr_dsp import design_lowpass
from sdr_dsp.sources import FileSource
from sdr_dsp.stream import (Pipeline, StreamingFIR, StreamingDecimator,
                            StreamingFMDemod, StreamingDeemphasis)

levels = []
pipe = (Pipeline(FileSource("sample_data/fm_2Msps.iq", block_size=262_144))
        .add(StreamingFIR(design_lowpass(2e6, 100e3)), "channel filter")
        .add(StreamingDecimator(8), "to 250 kHz")
        .add(StreamingFMDemod(250e3, 75e3), "FM demod")
        .add(StreamingDeemphasis(250e3), "de-emphasis")
        .tap(lambda block: levels.append(float(np.std(block))), "level meter"))
audio_blocks = pipe.run()          # or pipe.run(sink=...) to consume blocks as they come
```

Swap `FileSource` for a live radio (see `examples/hackrf_capture.py`) and the
rest is unchanged.

### Correct Errors

The K=7, rate-1/2 convolutional code with soft-decision Viterbi decoding:

```python
import numpy as np
from sdr_dsp import conv_encode, viterbi_decode

rng = np.random.default_rng(0)
bits = rng.integers(0, 2, 1000).astype(np.uint8)
coded = conv_encode(bits)
received = 2.0 * coded - 1 + rng.normal(0, 0.8, coded.size)   # noisy BPSK amplitudes
decoded = viterbi_decode(received).bits
print(int(((received > 0) != coded).sum()), "channel errors ->",
      int((decoded != bits).sum()), "after decoding")
```

## What's in the box

- `sdr_dsp.core` -- the DSP itself, arrays in, arrays out:
  - filters: FIR design and application, IIR (`design_iir`, `iir_apply`),
    notch, matched filters, root-raised-cosine and Gaussian pulses;
  - rate change and mixing: decimation, interpolation, polyphase and
    fractional resampling, CIC, frequency shifting, channelizers;
  - analysis: PSD, spectrogram, occupied bandwidth, SNR and power,
    burst and peak detection, symbol-rate and CFO estimation, capture health;
  - demodulators and matching modulators: FM (with stereo), AM, SSB, DSB-SC,
    CW, OOK and n-ASK, 2- and n-level FSK, GFSK, MSK, BPSK, DBPSK, QPSK,
    DQPSK, 8-PSK, 16-QAM, DSSS, FHSS hop detection;
  - recovery: symbol timing (Gardner, early-late, Mueller-Müller), Costas
    carrier recovery, a PLL, LMS and CMA equalizers, AGC, squelch, IQ
    imbalance and DC correction;
  - framing and coding: frames with sync word and CRC-16, whitening and
    scrambling, Manchester and differential coding, Hamming(7,4), the K=7
    convolutional code with a soft-decision Viterbi decoder;
  - testing tools: a channel simulator (noise, frequency offset, delay and
    more), bit error rate measurement, and theoretical BER curves.
- `sdr_dsp.stream` -- `Pipeline` plus block-wise stages (`StreamingFIR`,
  `StreamingIIR`, `StreamingDecimator`, `StreamingResampler`,
  `StreamingMixer`, `StreamingFMDemod`, `StreamingDeemphasis`,
  `StreamingPSD`) that carry their state across blocks.
- `sdr_dsp.sources` -- where IQ comes from: the `IQSource` protocol,
  `ArraySource`, `FileSource` (SigMF).
- `sdr_dsp.sinks` -- where results go: `write_wav`, `write_iq`, plot sinks,
  and the `TXSink` protocol with a `LoopbackSink` for tests.
- `sdr_dsp.io` -- SigMF read/write (`load_iq`, `read_meta`), ci8 captures in,
  cf32 out, annotations.
- `sdr_dsp.link` -- the framed link protocol: windowed ARQ engine and
  pluggable drivers, proven station-to-station in loopback.

The full API, generated from the code, is the
[API handbook](https://github.com/LC-Linkous/sdr_dsp_python/blob/main/docs/dev_handbook/sdr_dsp_API_HANDBOOK.md).

## Status

The public API follows semantic versioning from 1.0.0 (the
[changelog](https://github.com/LC-Linkous/sdr_dsp_python/blob/main/CHANGELOG.md)
says what counts as public). The receive path is
complete and tested in software, and every digital demodulator is held to
its theoretical bit error rate. FM is the only scheme validated on a real
over-the-air capture. The transmit path is verified on air (a Morse ID heard
on an FM handheld, a BLE advertisement decoded by a phone); the ARQ link
closes the loop in loopback but has not yet been characterized on a wired
bench. The
[repository README](https://github.com/LC-Linkous/sdr_dsp_python#status) has
the details.

## Documentation

- [`docs/README.md`](https://github.com/LC-Linkous/sdr_dsp_python/blob/main/docs/README.md) -- index of all the documentation.
- [`docs/MODULATIONS.md`](https://github.com/LC-Linkous/sdr_dsp_python/blob/main/docs/MODULATIONS.md) -- what's supported and what "supported" means per scheme.
- [`docs/EXAMPLES.md`](https://github.com/LC-Linkous/sdr_dsp_python/blob/main/docs/EXAMPLES.md) -- catalog of every runnable script in [`examples/`](https://github.com/LC-Linkous/sdr_dsp_python/blob/main/sdr_dsp/examples).
- [`docs/sdr_dsp_REFERENCE.md`](https://github.com/LC-Linkous/sdr_dsp_python/blob/main/docs/sdr_dsp_REFERENCE.md) -- the comprehensive technical reference (architecture, module map, usage, limitations).
- [`docs/HARDWARE.md`](https://github.com/LC-Linkous/sdr_dsp_python/blob/main/docs/HARDWARE.md) -- what a HackRF One can and can't do, and how that shapes the demods.
- [`docs/DC_SPIKE.md`](https://github.com/LC-Linkous/sdr_dsp_python/blob/main/docs/DC_SPIKE.md) -- the offset-tuning recipe every direct-conversion capture needs.
- [`docs/ADDING_AN_SDR.md`](https://github.com/LC-Linkous/sdr_dsp_python/blob/main/docs/ADDING_AN_SDR.md) -- the `IQSource`/`TXSink` seam and how to port to another radio.
- [`CONTRIBUTING.md`](https://github.com/LC-Linkous/sdr_dsp_python/blob/main/CONTRIBUTING.md) -- bug reports, captures, and pull requests.
- [`CHANGELOG.md`](https://github.com/LC-Linkous/sdr_dsp_python/blob/main/CHANGELOG.md) -- user-facing changes by version.

## License

GNU General Public License, version 2 or (at your option) any later version
(`GPL-2.0-or-later`). Released AS-IS. You are responsible for operating your
hardware safely and legally, particularly when transmitting.

---

*The documentation is being AI-summarized to fix spelling and make the
development easier to follow. All mistakes are human, and will likely take a
revision or two to fix experimentally.*