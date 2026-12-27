# Examples

A catalog of every script in `examples/`, grouped by what it teaches or does.
Most run on a file or synthesize their own signal (no hardware). The
**Needs** column flags anything beyond the library's numpy + scipy:

- **plot** — matplotlib (`uv sync --extra plotting`); the example is a plot
  and stops with an install hint without it
- **plot (opt.)** — plots only when asked (`--plot`, or by default with a
  `--no-plot` switch); without matplotlib it still runs and prints its results
- **audio** — sounddevice (`uv sync --extra audio`)
- **HW** — a live HackRF + the hackrf-tools binaries (`uv sync --extra examples-hackrf`)
- *(blank)* — runs on the library alone, on a file or a synthesized signal

To run any example: `uv run python examples/<name>.py` (add `--help` for options).
The fast setup for everything: `uv sync --extra examples`.

---

## Getting started / data inspection

| Example | What it does | Needs |
|---|---|---|
| `inspect_capture.py` | "What did I just capture?" Prints datatype, rate, center frequency, duration, power, DC offset, and clipping for any SigMF file. The first tool to reach for when something looks wrong. | |
| `iq_basics.py` | "What *is* IQ data?" Visualizes a signal three ways — the complex plane, magnitude, and phase over time — to build intuition for quadrature samples. | plot |
| `signal_survey.py` | Measures power, occupied bandwidth, and SNR across one or more captures. The triage step: what's here and how strong? | |

## DSP fundamentals (teaching)

| Example | What it does | Needs |
|---|---|---|
| `windowing_demo.py` | Why FFT windows matter: the same tone through rectangular / Hann / Blackman windows, showing spectral leakage shrink. | plot |
| `nyquist_aliasing_demo.py` | See a tone alias to the wrong frequency when undersampled — the sampling theorem made visual. | plot |
| `dc_offset_demo.py` | The center DC spike (LO leakage) every direct-conversion SDR produces, and the one-line fix. | plot |
| `filter_explorer.py` | "What does a filter actually do?" Shows a filter's frequency response next to a real signal's spectrum before and after. | plot |
| `decimation_stages.py` | Why multi-stage decimation beats one big step — same result, less work, shown with timing. | plot (opt.) |
| `spectrogram_chirp.py` | A frequency sweep drawn as a diagonal line in time-frequency. The satisfying one. | plot |
| `matched_filter_demo.py` | Pull a known pattern out of heavy noise by correlation — the optimal detector, made visible. | plot |
| `agc_demo.py` | Stabilize a fading signal with AGC — and *see* what the loop did, because the AGC hands back the exact gain it applied. | plot |
| `resampler_benchmark.py` | The library's resampler vs scipy: speed and numerical agreement. Demonstrates the "implement it, then verify against the oracle" philosophy. | plot (opt.) |

## Spectral analysis

| Example | What it does | Needs |
|---|---|---|
| `spectrum_analyzer.py` | A proper PSD display with noise-floor estimate and peak markers; `--no-plot` prints them instead. | plot (opt.) |
| `waterfall.py` | Offline spectrogram (time-frequency heatmap) of a recording. | plot |

## Filtering and channelization

| Example | What it does | Needs |
|---|---|---|
| `channelizer.py` | Pull one narrow channel out of a wide capture: tune → filter → decimate, tied together. | |

## Analog demodulation

| Example | What it does | Needs |
|---|---|---|
| `fm_receiver.py` | FM broadcast receiver: file → filter → FM demod → resample → WAV. The end-to-end demo. | |
| `am_receiver.py` | AM demodulation (aircraft, broadcast, shortwave): file → audio WAV. | |
| `ssb_receiver.py` | Single-sideband (USB/LSB) voice to audio — ham/marine/aviation HF. Try the wrong sideband to hear why it matters. | |
| `dsb_sc_demo.py` | Double-sideband suppressed-carrier demod; shows the carrier suppressed vs plain AM. | |
| `cw_decoder.py` | Decode Morse code (CW) from a keyed tone — envelope, timing, and a Morse lookup. | |

## Digital demodulation — amplitude & frequency

| Example | What it does | Needs |
|---|---|---|
| `ook_decoder.py` | Decode on-off keying (e.g. a 433 MHz key fob): envelope → threshold → timing → bits. | |
| `nask_decoder.py` | Multi-level amplitude-shift keying (4-ASK): more bits per symbol, tighter spacing. | |
| `fsk_decoder.py` | Decode FSK — the ISM-band workhorse (weather stations, TPMS, sensors, pagers). Handles 2-FSK and 4-FSK. | |

## Digital demodulation — phase & QAM

| Example | What it does | Needs |
|---|---|---|
| `differential_psk_demo.py` | DBPSK / DQPSK — phase decoding with **no** carrier recovery; proves a constant phase offset cancels out. | |
| `constellation_recovery.py` | Watch carrier + timing recovery clean a scrambled BPSK/QPSK constellation into readable clusters, with the loop error converging. The visual payoff of the recovery layer. | plot |

## Spread spectrum

| Example | What it does | Needs |
|---|---|---|
| `dsss_demo.py` | Despread a direct-sequence signal with a known code — pulls the signal out from *under* the noise floor (processing gain). | |
| `fhss_visualizer.py` | See a frequency-hopping signal jump channels in a spectrogram, with the detected hop track overlaid. | plot |

## Transmit & link

The TX arc, in build order — each script is one phase of "the library can now transmit":

| Example | What it does | Needs |
|---|---|---|
| `modulate_demo.py` | Generate signals and decode them back. Proves the FM, AM, OOK, FSK, BPSK and QPSK modulators by closing the loop — `demod(modulate(x)) == x`, entirely in software. | plot (opt.) |
| `packet_loopback.py` | Send a verifiable *packet* — `[preamble][sync][length][payload][CRC]` — through frame → modulate → channel → demod → `find_frames`, with the CRC deciding whether it survived. | |
| `channel_sweep.py` | Send a framed packet through worsening simulated channels (SNR sweep, optional CFO) and report where the link breaks. | |
| `two_station_link.py` | The capstone: two stations exchanging acked messages over the ARQ link protocol, with a forced frame drop showing a retransmit — all in software. `--save` records the exchange and `--replay` plays it back with no transmission (use the same `--window` for both). The template to copy for bench work. | |
| `transmit_examples.py` | Across the sink seam: for each of OOK / FSK / BPSK / QPSK, build a real frame, modulate it, key it out through a `TXSink` (the loopback sink by default), read it back and decode it. Proves `demod(modulate(x)) == x` through the same protocol boundary a real radio sits behind. `--sink hackrf` drives the HackRF sink unarmed instead: it stops at the arming guard and never keys up. | |

## Measurement & detection

| Example | What it does | Needs |
|---|---|---|
| `burst_detector.py` | Find packet bursts in a mostly-silent capture: energy detection with gap-merging and minimum-length filtering. | |
| `annotate_bursts.py` | The detect → label → save → reload workflow: detected bursts become SigMF annotations in the recording's sidecar, readable by any SigMF-aware tool. | |
| `cfo_demo.py` | Measure a carrier frequency offset — and only correct it if you ask. Embodies the measure-don't-auto-apply principle. | |
| `power_calibration.py` | Turn dBFS into absolute dBm via a one-time calibration against a known reference (opt-in, advanced; only valid for the gain/frequency measured). | |
| `gain_search_demo.py` | Auto-gain a radio the library has never seen by describing its knobs as a `GainModel`: the same `search_gain_model` engine runs on a simulated HackRF (LNA + amp + VGA), an RTL-SDR (one knob) and a hand-built two-stage radio, choosing the front end by measured pilot quality and the level stage by ADC fill. `--antenna` sets signal strength; `--trace` shows every probe. | |

## Impairment modeling & extraction

Analog hardware stamps a physical signature onto everything a radio transmits.
The library can synthesize those impairments and measure them back out — the
same verify-against-truth loop as the rest of the library. (Turning the extracted
features into a device *identity* is application logic that lives outside this
library; see §13 of [`sdr_dsp_REFERENCE.md`](sdr_dsp_REFERENCE.md).)

| Example | What it does | Needs |
|---|---|---|
| `impairment_extraction.py` | Stamp a known impairment (I/Q imbalance, PA nonlinearity, phase noise, CFO) onto a clean signal, then recover it with the estimators; and the error-cloud centerpiece — same 16-QAM and noise under four impairments, showing the error *geometry* (not size) is the signature. With `--plot`, see the clouds. | plot (opt.) |

## Streaming

| Example | What it does | Needs |
|---|---|---|
| `live_pipeline_fm.py` | Streaming FM demod with a live text level-meter tap and a per-stage timing profile — the "watch it happen" demo. Runs on a capture file, or on a synthetic station with no arguments. | |

## Live hardware (HackRF)

| Example | What it does | Needs |
|---|---|---|
| `hackrf_capture.py` | The capture helper — implements the `IQSource` protocol from outside the library. The reference for wiring in any SDR. Not run directly; imported by the live examples. | HW |
| `hackrf_sink.py` | The transmit mirror of `hackrf_capture.py` — implements the `TXSink` protocol from outside the library, so the core can transmit through a HackRF without knowing about it. Pair with the LiveLink driver to run ARQ over real radio. Refuses to transmit until `armed=True`; a looping transmit needs `max_duration`, and Ctrl-C stops it within about a second. **Read the in-file transmit warning before keying up.** | HW |
| `cw_beacon.py` | The first on-air transmit test: "VVV DE <callsign>" in Morse as a keyed 700 Hz tone on FM (MCW), which any 2 m / 70 cm FM handheld hears. `cw_encode` → soft keying → `fm_modulate` → block-wise interpolation and offset tuning → `HackRFSink`. Without `--transmit` it only builds the signal, decodes it back with the library, and writes the audio the handheld should play. For licensed amateurs, with their own callsign (`--call`). | HW (to transmit) |
| `noaa_weather_radio.py` | NOAA Weather Radio: one capture holds all seven channels (162.400–162.550 MHz); it measures each, records the strongest through a streaming FM chain to a WAV, and decodes SAME alert headers (520.83 bit/s AFSK) with `fsk_demod`. Receive only. `--file` runs it on a capture. | HW (or `--file`) |
| `narrowband_recorder.py` | Records one narrow channel (CW, SSB, AM) as a small SigMF file: tunes 100 kHz off, mixes the target to 0 Hz, and decimates 2 Msps → 125 kHz → 25 kHz on the fly. About 12 MB a minute, ready for `ssb_demod`, `am_demod` or `cw_decode`. Receive only. | HW (or `--file`) |
| `ble_receiver.py` | Receives BLE advertisements on channel 37: burst detection, `fsk_demod` with an automatic threshold (absorbs the transmitter's frequency error), `sample_symbols`, CRC-24 and de-whitening, then a per-device table with level and a data-aided frequency-offset estimate. The receive twin of `ble_beacon.py`. Receive only. | HW (or `--file`) |
| `ble_beacon.py` | A Bluetooth Low Energy advertisement a phone's scanner app lists by name: preamble, access address, PDU, CRC-24 and whitening per the Core Specification, GFSK at 1 Msym/s, on channel 37 (2402 MHz). The CRC and whitening are tested against independent reference values. Without `--transmit` it only builds the packet and receives it back with the library. | HW (to transmit) |
| `hackrf_probe.py` | The HackRF version of `sdr_dsp.sources.probe`: short measurement captures through a temporary file, not a pipe, with the `lna, vga, amp` signature. Imported by the live examples; run it directly for a health check of one frequency (`--freq 98.5e6`, optionally `--search-gain`). | HW |
| `live_433_capture.py` | Capture a 433 MHz burst (e.g. a key fob) and save it for the OOK/FSK decoders to run on offline. | HW |
| `live_fm_listen.py` | Tune an FM station and play it through your speakers in real time. | HW, audio |
| `live_spectrum.py` | Live spectrum display from the HackRF — "what's on this frequency right now?" | HW, plot |
| `fm_band_explorer.py` | Interactive: sweep the FM band, click a station, and watch the tuned channel live. Built for answering "why am I not hearing anything?" — the band sweep with detected peaks, the tuned channel's spectrum, and its ADC level and channel-above-noise readout are on screen at once. Visual only (no audio); `--simulate` runs it without a radio. | HW, plot |
| `collect_sample_data.py` | Read-only collection tool: records real captures with SigMF sidecars and a health check into `./captures/` (or `--out-dir`), so the file-based examples have genuine signals to run against. It never writes into `sample_data/`; promote a capture there with `tools/promote_to_sample_data.py`. Receive and sweep only; never transmits. | HW |
| `sdr_adapter_template.py` | A fill-in-the-blanks adapter for a *new* SDR: copy it, complete the four marked spots, and you have an `IQSource` (and optionally a `TXSink`) the core drives with no change to `src/`. Running it as-is drives a fake device through the same checks; the modularity claim made concrete. | |

---

## Notes

- **Every demodulation function** in the library has a unit test, and every
  digital one is also held to its theoretical bit error rate
  (`tests/test_ber_theory.py`); most have a dedicated example here. The
  current gaps: `psk8_demod` and `qam16_demod` have no dedicated example (the
  recovery layer they depend on is shown in `constellation_recovery.py`, and
  the BPSK/QPSK loop closes in `modulate_demo.py`).
- **Not shown in any example yet** (tested, documented in the API handbook,
  candidates for the next example round): the equalizers (`lms_equalize`,
  `cma_equalize`), `correct_iq_imbalance`, IIR design and `notch`,
  `frequency_response`, `squelch`, `pll`, `resample_fractional` and
  `cic_decimate`, the coding functions (Manchester, differential, Hamming,
  convolutional + Viterbi, scrambling), `bit_error_rate` / `ber_theory`, and
  the newer modulators (8-PSK, 16-QAM, DBPSK, DQPSK, M-ASK, M-FSK, MSK). GFSK
  is used by `ble_beacon.py`.
  See `docs/sdr_dsp_REFERENCE.md` for the function-by-function map.
- **Capture targets for the live examples:** FM broadcast (88–108 MHz) → FM
  receiver; aircraft band (~120 MHz AM) → AM receiver; ham HF → SSB/CW; 433/915
  MHz ISM → OOK/FSK/burst detection; 2.4 GHz → FHSS visualizer. The `live_*`
  capture scripts save SigMF files so the offline decoders can run on real data
  repeatedly.