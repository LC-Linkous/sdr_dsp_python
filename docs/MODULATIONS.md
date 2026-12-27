# Modulation Support

This library demodulates the modulations you actually encounter on accessible
bands with a software-defined radio: analog voice, ISM-band digital schemes, and
the approachable digital phase/frequency/amplitude families, plus the pieces
a receiver chain around them needs: recovery loops, adaptive equalizers
(`lms_equalize`, `cma_equalize`), line codes, scrambling and FEC
(`core.coding`). Protocol stacks (a specific standard's framing, interleaving
and higher layers) are out of scope: the library gives the building blocks.

The status column is honest about what "supported" means:

- **Supported** — the algorithm is sound and not fragile, and is tested on
  synthetic ground truth. For every digital scheme that includes a bit error
  rate curve against the closed-form AWGN result (see "Measured against
  theory" below). Validated on real over-the-air signals so far: broadcast
  FM and narrowband FM (NOAA Weather Radio) on receive, GFSK on receive (BLE
  advertisements from an ESP32 and a phone, every packet passing its CRC),
  and MCW and GFSK on transmit (heard on an FM handheld, decoded by a phone).
  The rest are expected to work on a reasonable real signal but have not
  yet been checked against one.
- **Demonstrable** — works on a clean/strong capture or a known parameter (e.g.
  a known spreading code). The principle is real; robust low-SNR reception is
  not claimed.
- **Visualize-only** — we can show it (spectrogram) and detect structure, but
  not decode the data.
- **Out of scope** — not provided, with the reason.

## Status table

| Modulation | Family | Function(s) | Status | Notes |
|---|---|---|---|---|
| AM | analog amplitude | `am_demod` | Supported | Envelope, optional DC block. Aircraft, broadcast, shortwave. |
| FM | analog frequency | `fm_demod` | Supported | Phase discriminator. Broadcast, NOAA, ham. |
| SSB (USB/LSB) | analog | `ssb_demod` | Supported | Sideband selected in frequency domain. Ham voice, marine/aviation HF. |
| DSB-SC | analog | `dsb_sc_demod` | Supported | Both sidebands, carrier suppressed. The AM/SSB midpoint. |
| CW / Morse | on-off (audio) | `cw_decode` | Supported | Takes the keyed on/off samples (tone → `ook_envelope` → `ook_slice` first), then timing + lookup. Hand-keyed timing is loose; may need tuning. |
| OOK / ASK | digital amplitude | `ook_envelope`, `ook_slice` | Supported | Key fobs, cheap ISM sensors, garage doors. The bits are usually line-coded on top: many remotes use pulse-width coding (decoded from the pulse lengths), some sensors Manchester (`manchester_decode`). |
| M-ASK (4-ASK…) | digital amplitude | `nask_slice` | Supported | N amplitude levels, found automatically (k-means) or passed explicitly. |
| 2-FSK | digital frequency | `fsk_demod` | Supported | Weather stations, TPMS, IoT, POCSAG pagers. Pass `channel_bw_hz` (Carson bandwidth): without it the discriminator is ~6 dB worse. |
| 4-FSK / CPFSK | digital frequency | `fsk_demod_nlevel` | Supported | DMR, P25, some pagers. CPFSK recovers the same way. |
| GFSK | digital frequency | `fsk_demod` | Supported | Bluetooth, nRF24. `gfsk_modulate` transmits it. Validated over the air both ways with BLE (`examples/ble_beacon.py`, `examples/ble_receiver.py`). |
| MSK / GMSK | digital frequency | `fsk_demod` | Supported | GSM, AIS. `msk_modulate`, and `gfsk_modulate` with BT 0.3 for GMSK. Protocol framing out of scope. |
| BPSK | digital phase | `bpsk_demod` | Supported | `normalize_phase` (default on) removes a constant phase offset, with a 180° ambiguity; a frequency offset needs `carrier_recovery`. PSK31, data links. |
| QPSK | digital phase | `qpsk_demod` | Supported | Coherent; recover carrier + timing first. Gray-coded. Satellites, data links. |
| 8-PSK | digital phase | `psk8_demod` | Supported | Coherent; 45° spacing demands good recovery and ~3.5 dB more Eb/N0 than QPSK for the same bit error rate. |
| DBPSK / DQPSK | digital phase | `dbpsk_demod`, `dqpsk_demod` | Supported | Differential — **no carrier recovery needed**. Robust, block-friendly. |
| QAM-16 | amplitude+phase | `qam16_demod` | Supported | Needs carrier + timing + amplitude scaling, and over the air an equalizer (`lms_equalize`); the tests recover it through a 4-tap multipath channel. |
| DSSS | spread spectrum | `dsss_despread` | Demonstrable | Despreads with a **known** code. Blind code recovery is out of scope. |
| FHSS | spread spectrum | `fhss_detect_hops` | Visualize-only | See and track hops via spectrogram. Blind decode needs the hop sequence — out of scope. |
| QAM-64/256 | amplitude+phase | — | Not provided | Not implemented yet; the equalizer they need exists. 64-QAM needs roughly 20-25 dB SNR, within reach of an 8-bit SDR on a strong signal. |
| Higher PSK (16-PSK+) | digital phase | — | Out of scope | SNR demands exceed practical use here. |
| FEC / channel coding | — | `core.coding` | Supported | Hamming(7,4); K=7 rate-1/2 convolutional code with hard/soft Viterbi; Manchester and differential coding; LFSR whitening and self-synchronizing scrambling. |

## Measured against theory

`tests/test_ber_theory.py` measures each digital demod's bit error rate in
AWGN at two Eb/N0 points and requires it within 0.5 dB of the closed-form
curve (1 dB for the FSK discriminator, which is not the optimum detector,
and for the full receive chain). `ber_theory` gives the curves:

| Scheme | Result |
|---|---|
| BPSK, QPSK, 8-PSK, 16-QAM (coherent, Gray) | on theory |
| DBPSK, DQPSK | on theory |
| OOK (envelope, automatic threshold) | on noncoherent theory; was 4-6 dB off before the threshold fix |
| 2-FSK (discriminator with `channel_bw_hz`) | within 1 dB of noncoherent theory; ~6 dB off without the filter |
| M-ASK, 4-FSK automatic levels | as good as the true levels |
| Full chain: RRC pulses, timing and carrier offset, matched filter, Gardner, Costas, demod | within 0.2-0.5 dB of theory at the loop defaults (the timing loop's jitter) |

The OOK, FSK and automatic-level tests failed on the code before the fixes,
which is how those problems were found; the coherent and differential PSK
and QAM demods were on theory from the start.

## What a demodulator returns

Two families, told apart by what one output sample means:

- **Sample-domain** demods (`am_demod`, `fm_demod`, `ssb_demod`, `dsb_sc_demod`,
  `ook_slice`, `fsk_demod`, `fsk_demod_nlevel`)
  return one bare array, one value per input sample (audio, or a per-sample
  decision). The frequency discriminators (`fm_demod`, `fsk_demod`,
  `fsk_demod_nlevel`) work on the phase step between neighbouring samples,
  so they return one value fewer than they were given. Slicing to symbols is
  a separate step: `sample_symbols` finds the symbol centres from the
  transitions, `slice_to_symbols` reads run lengths. Two are the odd ones out:
  `dsss_despread` integrates over each code period and returns one value per
  code period (per data symbol), and `cw_decode` returns the decoded text.
- **Symbol-domain** demods (`bpsk_demod`, `dbpsk_demod`, `qpsk_demod`,
  `dqpsk_demod`, `psk8_demod`, `qam16_demod`) take one complex sample per
  symbol and return a `DemodResult` NamedTuple: `.bits` (0/1 array) and
  `.soft` (the soft decisions or constellation points the bits were sliced
  from, for EVM and plotting). It unpacks like a pair --
  `bits, soft = qpsk_demod(symbols)` -- and `find_frames` wants `.bits`, not
  the tuple.

## The recovery layer

Coherent demods (BPSK, QPSK, 8-PSK, QAM-16) need the carrier and symbol timing
recovered first. Those are **separate, composable primitives** in `core.sync`:

- `carrier_recovery(iq, method="costas"|"decision_directed", order=2|4)`
- `symbol_sync(iq, sps, method="gardner"|"early_late"|"mueller_muller")`
- `pll(iq, sample_rate)` for an unmodulated tone or residual carrier (a
  pilot, a beacon); the two above are for modulated signals.

A typical coherent chain is matched filter → `symbol_sync` → (over the air)
`lms_equalize` or `cma_equalize` → `carrier_recovery` → demod.

They are kept separate (not hidden inside the demods) so you compose the
recovery you want, can test it in isolation, and can inspect convergence.
`carrier_recovery` and `symbol_sync` optionally return per-sample diagnostics
(error, estimate, lock trace) and can log them to CSV; `pll` always returns
its phase, frequency and error. `loop_bw` is the loop's noise bandwidth and
is tested as such (`tests/test_sync.py`). The library never auto-recovers;
nothing is assumed.

The differential demods (DBPSK/DQPSK) deliberately need **no** carrier recovery
— they encode bits in phase *changes*, so a constant offset cancels. That makes
them the most robust digital choice when you don't want a carrier loop.