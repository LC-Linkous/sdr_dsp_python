# sdr_dsp_python

[![PyPI version](https://badge.fury.io/py/sdr-dsp.svg)](https://badge.fury.io/py/sdr-dsp)
[![Python versions](https://img.shields.io/pypi/pyversions/sdr-dsp.svg)](https://pypi.org/project/sdr-dsp/)
[![PyPI - Wheel](https://img.shields.io/pypi/wheel/sdr-dsp.svg)](https://pypi.org/project/sdr-dsp/)
[![Downloads](https://static.pepy.tech/badge/sdr-dsp)](https://pepy.tech/project/sdr-dsp)
[![License: GPL v2+](https://img.shields.io/badge/License-GPL_v2%2B-blue.svg)](https://www.gnu.org/licenses/old-licenses/gpl-2.0.en.html)
[![Tests](https://github.com/LC-Linkous/sdr_dsp_python/actions/workflows/tests.yml/badge.svg)](https://github.com/LC-Linkous/sdr_dsp_python/actions/workflows/tests.yml)


## A personal DSP library for software-defined radio, in Python

A personal, fully-functional DSP library for software-defined radio, written in
Python. It consumes IQ samples from a file or a live SDR and turns them into
filtered channels, spectra, demodulated audio, and decoded frames -- and runs
the other way too, so a full loop from RX through processing to TX is possible.

It is a **library, not a framework**: you import functions and compose the
pipeline yourself in plain Python. There is no runtime, scheduler, flowgraph
engine, or GUI, and it is **not** a GNU Radio replacement. The core needs only
numpy and scipy and imports no radio; device adapters live at the edges. It is
developed and tested against a HackRF One (through
[hackrfpy](https://github.com/LC-Linkous/hackRF_python)), but processes IQ from
any source.

This README is a tour: how the pieces fit, what the output looks like, and
runnable examples. The full API is in the
[API handbook](docs/dev_handbook/sdr_dsp_API_HANDBOOK.md), and what is
validated on real radio versus in software only is under [Status](#status).

The primary GitHub: [https://github.com/LC-Linkous/sdr_dsp_python](https://github.com/LC-Linkous/sdr_dsp_python)


## Table of Contents

* [Install](#install)
* [How It Fits Together](#how-it-fits-together)
* [What It Looks Like](#what-it-looks-like)
* [Usage Examples](#usage-examples)
    * [Hear a Station](#hear-a-station)
    * [Check a Capture Before Decoding It](#check-a-capture-before-decoding-it)
    * [A Digital Receive Chain](#a-digital-receive-chain)
    * [Send and Receive a Packet](#send-and-receive-a-packet)
    * [Stream It](#stream-it)
    * [Correct Errors](#correct-errors)
    * [Runnable Examples](#runnable-examples)
* [Sample Data](#sample-data)
* [Status](#status)
* [Documentation](#documentation)
* [FAQs](#faqs)
* [References](#references)
* [Contributing](#contributing)
* [Licensing](#licensing)


## Install

```bash
pip install sdr-dsp                      # the library: numpy + scipy only
pip install "sdr-dsp[examples]"          # + matplotlib, sounddevice, hackrfpy for the example scripts
```

For a development checkout, the installable project lives one level down in
[`sdr_dsp/`](sdr_dsp/) (that is where `pyproject.toml` is). Run
[uv](https://docs.astral.sh/uv/) from there:

```bash
cd sdr_dsp
uv sync                     # library + test suite + dev tools (editable)
uv run pytest               # hardware tests are deselected by default
```

The individual extras (`plotting`, `audio`, `examples-hackrf`) are listed in
[`sdr_dsp/README.md`](sdr_dsp/README.md). Python 3.11 to 3.14, on Windows,
Linux and macOS; CI runs all twelve combinations.


## How It Fits Together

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

## What It Looks Like

The repository ships a real broadcast FM capture. Here is what the library
sees in it: the station in its 2 MHz of spectrum, and, after `fm_demod`, the
FM composite with the mono audio, the 19 kHz stereo pilot, the stereo
difference signal and RDS data.

![Spectrum of the sample FM capture and its demodulated composite](docs/images/readme_fm_station.png)

Digital signals need their symbol timing and carrier recovered before they
can be decoded. The recovery loops are separate functions, so each step is
visible:

![QPSK constellation before and after timing and carrier recovery](docs/images/readme_recovery.png)

Every digital demodulator is tested against its theoretical bit error rate.
These are measured points from the library against the closed-form curves:

![Measured bit error rates against theory for QPSK, DQPSK, 8-PSK and 16-QAM](docs/images/readme_ber.png)

All three figures are regenerated from the code by
`tools/make_readme_figures.py`.

## Usage Examples

Each block runs on its own from `sdr_dsp/` in a clone (`pip install` gets
the library, not `sample_data/`). The comments show what it prints.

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
DC spike out of the channel; [`docs/DC_SPIKE.md`](docs/DC_SPIKE.md) shows how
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

### Runnable Examples

There are 53 scripts in [`sdr_dsp/examples/`](sdr_dsp/examples), catalogued in
[`docs/EXAMPLES.md`](docs/EXAMPLES.md) with what each one needs. A few to
start with:

| Script | What it does | Needs |
|---|---|---|
| `fm_receiver.py` | broadcast FM from a capture to a WAV file, mono or stereo | library only |
| `inspect_capture.py` | format, power, DC offset and clipping of any recording | library only |
| `spectrum_analyzer.py` | spectrum and waterfall of a capture | `plotting` (optional) |
| `two_station_link.py` | two stations exchanging acknowledged frames, with a retransmit | library only |
| `live_fm_listen.py` | listen to a station live from a HackRF | `audio`, `examples-hackrf`, a HackRF |
| `cw_beacon.py` / `ble_beacon.py` | transmit tests: a Morse ID an FM handheld hears, a BLE advertisement a phone lists | library only for the dry run; `examples-hackrf` and a HackRF to transmit |

## Sample Data

`sdr_dsp/sample_data/fm_2Msps.iq` is the capture used above. Two longer
8 Msps recordings (80 MB each) are not stored in this repository, to keep
clones small: `uv run python tools/fetch_sample_data.py` downloads them from
[hackrfpy's repository](https://github.com/LC-Linkous/hackRF_python) and checks
them against their checksums. Nothing in the examples or tests needs them.
See [`sdr_dsp/sample_data/README.md`](sdr_dsp/sample_data/README.md).

## Documentation

- [`sdr_dsp/README.md`](sdr_dsp/README.md) -- the PyPI page: install, extras, and usage examples.
- [`docs/README.md`](docs/README.md) -- index of all the documentation.
- [`docs/MODULATIONS.md`](docs/MODULATIONS.md) -- which schemes are covered and what "supported" means for each.
- [`docs/EXAMPLES.md`](docs/EXAMPLES.md) -- catalog of the example scripts and what each needs.
- [`docs/sdr_dsp_REFERENCE.md`](docs/sdr_dsp_REFERENCE.md) -- the technical reference: architecture, module map, limitations.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) -- bug reports, captures, and pull requests.
- [`CHANGELOG.md`](CHANGELOG.md) -- user-facing changes by version.

## Status

The receive path is complete and tested in software: filtering, resampling,
spectral analysis, measurement, and demodulators from analog (FM/AM/SSB/CW)
through coherent digital (PSK/QAM) and spread spectrum (DSSS/FHSS). Every
digital demodulator is held to its theoretical bit error rate, and the full
receive chain is tested through the channel simulator.

Transmit and receive are both validated over the air with a HackRF One:
- **Receive:** broadcast FM, NOAA Weather Radio (narrowband FM), and BLE
  advertisements (GFSK) from an ESP32 and a phone, decoded with every packet
  passing its CRC (`examples/ble_receiver.py`).
- **Transmit:** a Morse ID heard on an FM handheld (`examples/cw_beacon.py`)
  and a BLE advertisement a phone decodes (`examples/ble_beacon.py`).

Still checked in software only: PSK, QAM and spread spectrum over a real
channel, and the ARQ link protocol between two radios (the wired bench tests
for fractional delay, drift and absolute gain staging need a second radio).

> [!NOTE]
> AI is being used to summarize the codebase and development notes into these
> docs. All mistakes are human, and will likely take a revision or two to fix.


## FAQs

### Is this a GNU Radio replacement?

No. GNU Radio is a framework with a scheduler, a block runtime and a GUI.
This is a set of functions you call from your own script. It suits
experiments, teaching, offline analysis of recordings, and small receivers
and links where you want to see every step in plain Python.

### Which radios does it work with?

Any source of complex IQ. The core takes numpy arrays and never imports a
radio. The repository includes a HackRF One adapter (through
[hackrfpy](https://github.com/LC-Linkous/hackRF_python)) as a reference;
[`docs/ADDING_AN_SDR.md`](docs/ADDING_AN_SDR.md) shows how to add another.

### Can I use it to transmit?

The library generates IQ; a sink hands it to a radio. Transmitting is your
responsibility: use the right band, power and load, and follow your local
regulations. The HackRF examples go through hackrfpy's transmit gate.

### Why numpy and scipy only?

So it installs anywhere Python does, with nothing to compile. scipy designs
the filters and serves as the oracle the library's own implementations are
tested against; numpy does the work.

### How is it tested?

Over 1,700 tests at 95%+ coverage, on three operating systems and four
Python versions, and against the oldest numpy and scipy it supports. The
digital demodulators are held to their theoretical bit error rates, the
recovery loops to their designed bandwidths, and the convolutional decoder
to its union bound.


## References

* Michael Rice, *Digital Communications: A Discrete-Time Approach*, 2009 --
  the loop-filter design used by the timing, carrier and phase-locked loops.
* K. Murota and K. Hirade, "GMSK Modulation for Digital Mobile Radio
  Telephony", *IEEE Transactions on Communications*, 1981 -- the GMSK
  occupied-bandwidth figures the GMSK tests check against.
* SigMF specification: [https://github.com/sigmf/SigMF](https://github.com/sigmf/SigMF)
* This project's sibling libraries (same author):
    * [hackRF_python](https://github.com/LC-Linkous/hackRF_python) -- the HackRF One wrapper used by the hardware examples
    * [tinySA_python](https://github.com/LC-Linkous/tinySA_python)
    * [nanoVNA_python](https://github.com/LC-Linkous/nanoVNA_python)


## Contributing

Bug reports, captures and pull requests are welcome; see
[`CONTRIBUTING.md`](CONTRIBUTING.md).


## Licensing

Licensed under the GNU General Public License, version 2 or (at your option)
any later version (SPDX: `GPL-2.0-or-later`). The text of version 2 is in
[`LICENSE`](LICENSE).

This software is released **AS-IS**, and there may be bugs. You are responsible for operating your hardware safely and legally,
particularly when transmitting.