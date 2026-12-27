# Changelog

User-facing changes to `sdr_dsp`, newest first. Versions follow
[Semantic Versioning](https://semver.org/). The public API is every name
exported in the `__all__` of `sdr_dsp` and of its subpackages (`core`,
`stream`, `sources`, `sinks`, `io`, `link`): within a major version those
keep their names, signatures and meaning. Underscore-prefixed modules and
names, the example scripts and the tools are not part of it. Release dates are the dates of the
`vX.Y.Z` git tags and the PyPI uploads.

The engineering history behind these entries (what was tried, what was
measured, why a design went the way it did) is in `docs/LOG.md`.

## 1.0.0

First public release, and the first on PyPI (`pip install sdr-dsp`). Earlier
version numbers were development checkpoints and were never published.

**Status.** The API is stable (see above), and transmit and receive are both
validated over the air with a HackRF One:
- receive: broadcast FM and NOAA Weather Radio (narrowband FM), and BLE
  advertisements (GFSK) from an ESP32 and a phone, every packet passing its
  CRC-24;
- transmit: a Morse ID (MCW on 2 m FM) heard on a handheld, and a BLE
  advertisement decoded by a phone.

Every digital demodulator is also held to its theoretical bit error rate.
Still checked in software only: the coherent schemes (PSK, QAM) and spread
spectrum over a real channel, and the library's own framing and link
protocol between two radios.
See `docs/MODULATIONS.md` for what "supported" means per scheme.

What is in it:

- **Receive.** FM demodulation with carrier-offset estimation and correction,
  de-emphasis, and a pilot-locked stereo decoder; AM, DSB-SC, SSB and CW;
  OOK/ASK; 2-FSK and N-level FSK; BPSK, DBPSK, QPSK, DQPSK and 8-PSK;
  16-QAM; DSSS despreading and FHSS hop detection. Every digital demod is
  tested against its closed-form AWGN bit error rate (`docs/MODULATIONS.md`,
  "Measured against theory").
- **Transmit.** A modulator for every digital demod (OOK, M-ASK, 2-FSK,
  M-FSK, GFSK, MSK, BPSK, DBPSK, QPSK, DQPSK, 8-PSK, 16-QAM) with
  root-raised-cosine or Gaussian pulse shaping; FM, AM and SSB modulation;
  `cw_encode` (Morse keying, the inverse of `cw_decode`); a `TXSink` protocol
  for device adapters, and a `LoopbackSink` for closed-loop software tests.
- **Core DSP.** FIR design (lowpass, highpass, bandpass, bandstop) and
  application; IIR design (Butterworth, Chebyshev I/II, elliptic, Bessel) as
  second-order sections, causal and zero-phase; a complex single-frequency
  `notch`; `frequency_response`; polyphase, arbitrary-ratio (Farrow) and CIC
  resampling; channelization (single channel and filter bank); mixing; PSD
  (mean, peak-hold, min and median) and spectrogram; AGC; squelch; carrier
  and symbol-timing recovery and a PLL; LMS and CMA equalizers; I/Q
  imbalance correction; burst detection; matched filtering;
  power/SNR/occupied-bandwidth/CFO measurement; bit error rate measurement
  and theory curves; capture health checks; calibration; a channel simulator
  with device impairments; and impairment feature extraction.
- **Coding.** Manchester and differential coding, Hamming(7,4), the K=7
  rate-1/2 convolutional code with hard- and soft-decision Viterbi, LFSR
  sequences, whitening and self-synchronizing scrambling.
- **Streaming.** `Pipeline`, plus block-wise stages (`StreamingFIR`,
  `StreamingIIR`, `StreamingDecimator`, `StreamingMixer`, `StreamingFMDemod`,
  `StreamingResampler`, `StreamingDeemphasis`, `StreamingPSD`, `AGC`) whose
  output matches the whole-record functions.
- **Link layer.** Framing with a sync word and CRC-16, and a windowed ARQ
  engine (stop-and-wait at window size 1) with simulated, replay and live
  drivers and a JSON event log.
- **I/O.** SigMF read and write with annotations; `FileSource` and
  `ArraySource`; WAV, IQ and plot sinks.
- **Gain search.** A device-agnostic `GainModel` and search routine, with
  models for the HackRF One and RTL-SDR.
- **Examples.** Runnable scripts for each of the above (`docs/EXAMPLES.md`),
  including HackRF One capture, transmit and probe adapters, and two
  transmit tests: a Morse ID beacon for an FM handheld (`cw_beacon.py`) and a
  BLE advertisement a phone can see (`ble_beacon.py`). Device adapters
  live in the examples, not in the library: the core depends on numpy and
  scipy only.

Requirements: Python 3.11 or later, numpy 1.26 or later, scipy 1.11 or
later. The package is fully type-annotated and ships `py.typed`. The HackRF
examples need hackrfpy 1.3.1 or later.

Conventions worth knowing before you start:

- Argument order is the same everywhere: the signal first, `sample_rate`
  straight after it (first when there is no signal), frequencies after
  that, with names ending in `_hz`: `tune_to_baseband(iq, sample_rate,
  offset_hz)`, `design_lowpass(sample_rate, cutoff_hz)`,
  `fsk_modulate(bits, sample_rate, samples_per_symbol, deviation_hz)`.
  Functions that write a file take the path first:
  `write_wav(path, audio, sample_rate)`.
- `channel_bw_hz` is always the full width of a channel.
- `channelize`, `channelize_bank`, `decimate`, `interpolate` and
  `resample_poly` remove their filters' delay by default, so output lines
  up with input; `compensate_delay=False` gives the causal result.
  `docs/sdr_dsp_REFERENCE.md` ("Timing") lists what every function does.
- IQ results are `complex64`; real-valued results are `float64`.
- Out-of-range arguments raise `ValueError` (wrong types `TypeError`) with a
  message of the form `"<name> must be <range>, got <value>"`, instead of
  returning a plausible wrong answer.
- The symbol-domain demodulators (PSK, QAM) return `DemodResult(bits, soft)`;
  pass `result.bits` to `find_frames`.
- String options are lowercase and matched exactly (`sideband="usb"`,
  `scaling="dbfs"`, `method="gardner"`); anything else raises `ValueError`
  listing the valid choices.
- Give `fsk_demod` / `fsk_demod_nlevel` the signal's bandwidth
  (`channel_bw_hz`, Carson's rule): without it the discriminator sees the
  noise of the whole sample rate and is ~6 dB worse.
