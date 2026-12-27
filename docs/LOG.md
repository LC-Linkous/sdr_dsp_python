LOG CREATION: July 2026
Modernization, standardation and a lot of spell checking have made major changes to 
the structure of the codebase. There's been a lot of improved modularity to eventually
expand to one or two other SDRs on my benchtop, but that means this codebase is now much
harder to read than the original version that was posted to GitHub. The following log has 
been implemented to track major updates and fixes. It's not complete because this is currently
under development. There's also features that have hooks, but have not been implemented yet. 



## 2026-12-27 — Receive on real signals: an ESP32 iBeacon and NOAA Weather Radio

**BLE** (`ble_receiver.py`, 5 s on channel 37, HackRF at LNA 24 / VGA 20,
ADC peak 47 counts):
- 37 packets, all 37 with a good CRC-24.
- The ESP32 beacon: 33 packets, ADV_SCAN_IND, carrying an iBeacon (Apple
  company ID 0x004C, type 02 15, UUID f0b0f0b0-0000-4000-8000-000000000001,
  major 1, minor 1, calibrated power -59 dBm).
  - Interval 106 ms: the 100 ms advertising interval plus BLE's random
    0-10 ms advDelay, as the spec has it.
  - Frequency offset +8.1 +- 1.3 kHz (about 3 ppm between the two radios);
    level -12.4 +- 0.8 dBFS.
- A second device sent Google's 0xFEF3 service data (likely an Android
  device): 4 packets, -21 kHz.
- `--name ESP32` matched nothing because the beacon sends no name. The
  device table now has a type column and a payload description (name, else
  iBeacon UUID/major/minor, manufacturer company ID or service UUID);
  `--name` matches the description, and an empty match says how many other
  devices were heard.

That is the first digital receive of real third-party transmitters: GFSK
demodulation, symbol timing, de-whitening and CRC all hold on real
oscillators.

**NOAA Weather Radio** (`noaa_weather_radio.py`, while travelling):
- The best channel (162.525 MHz) was 7.5 dB above the noise, and the audio
  was mostly static. From the 50 kHz channel file:
  - the carrier is 130 Hz off frequency, so the chain locked to a real
    station;
  - the voice band is only 2.3 dB above the 6-10 kHz hiss, and the level is
    flat second to second: noise, not speech. FM needs about 10-12 dB before
    the static clears.
- The ADC peak was 5 of 128 counts. The script's default gains (24/20) were
  lower than the capture helper's 32/28, which were chosen because low gains
  give near-empty 8-bit captures. `capture_health` said "stuck_dc", which is
  literally true (at 5 counts the HackRF's DC offset is bigger than the
  signal) but points the wrong way.
  - The defaults are now 32/28.
  - `noaa_weather_radio`, `narrowband_recorder` and `ble_receiver` now say
    "the ADC is barely used: raise --lna / --vga" below 20 counts.
  - The weak-channel warning now says FM needs 10-12 dB.
- SAME is still unrecorded: it needs the local office's weekly test.

**Status.** Transmit (MCW, GFSK) and receive (wideband and narrowband FM,
GFSK) are confirmed over the air, so the docs no longer describe either as
untested. The PyPI classifier is now "5 - Production/Stable". Still
software-only: PSK/QAM and spread spectrum over a real channel, the
library's framing and ARQ between two radios, and absolute power
calibration.

## 2026-12-27 — TX gain curve; NOAA weather radio, BLE receiver, narrowband recorder

**Results from the bench** (KY4ZR, Windows):
- The Ctrl-C fix works: both beacons stop at once.
- TX gain, measured as BLE RSSI on a phone about 6 ft away with the
  telescoping antenna: -108 dBm at --tx-gain 0, -77 dBm at 30. That is 31 dB
  over 30 dB of gain, about 1 dB per dB.

**New examples, for the next real-signal tests:**
- `examples/noaa_weather_radio.py`: one 2 Msps capture tuned to 162.300 MHz
  holds all seven NWR channels 100-250 kHz above the LO.
  - It ranks the channels, records the strongest through a streaming FM
    chain (2 Msps -> 50 kHz -> 12.5 kHz audio) to WAV, and decodes SAME
    headers with `fsk_demod`.
  - The bit clock is found by trying every sampling phase and byte alignment
    for the preamble + ZCZC/NNNN pattern, because voice around the bursts
    would bias a clock estimated over the whole recording.
  - On a synthetic capture, a SAME header is decoded after the full
    FM/interpolate/mix/filter/demod round trip. The chain runs at 0.32 of
    real time on the 2-core CI-class machine.
  - De-emphasis is optional (off by default): no published NWR pre-emphasis
    figure was found.
- `examples/ble_receiver.py`: the receive twin of `ble_beacon.py`, for the
  ESP32 test.
  - Bursts are detected 12 dB above the measured noise floor, not by
    `find_bursts`' automatic threshold, which sits at half the strongest
    peak and would miss weak devices next to a phone.
  - Demodulation: `fsk_demod` with its automatic threshold (which absorbs
    the transmitter's frequency error), `sample_symbols`, then the access
    address, CRC and parse.
  - The frequency offset is estimated from the data. A plain mean, or the
    midpoint of the 1 and 0 frequencies, read a 40 kHz offset as 47-65 kHz,
    because the GFSK intersymbol interference does not average out over one
    short packet. The data-aided estimate regenerates the decoded bits'
    trajectory and takes the median difference: within 2 kHz at high SNR,
    and decoding across BLE's +-150 kHz offset range at 11 dB SNR.
  - Devices are grouped by address, with names taken only from good-CRC
    packets: a corrupted packet's name can be garbage.
  - `ble_beacon.parse_packet` now handles every advertising PDU type and
    fills AdvA/AdvData only for the types that carry them.
- `examples/narrowband_recorder.py`: one channel cut to 25 kHz on the fly
  (2 Msps -> 125 kHz -> 25 kHz), about 12 MB a minute, for HF captures
  (W1AW CW, WWV, SSB) small enough to send.
- `test_examples_smoke` now puts the script's folder on `sys.path` as
  `python examples/x.py` does, so an example may import a sibling at module
  level (`ble_receiver` imports `ble_beacon`'s packet layer). The ban on
  `sys.path` edits inside examples stays.

## 2026-12-27 — Transmit enabled: HackRFSink, cw_encode, Morse and BLE beacons

The transmit path had never been keyed: `HackRFSink.transmit()` stopped at
`NotImplementedError`. This change adds what an on-air test needs.

- **`HackRFSink.transmit(iq, *, repeat=False, max_duration=None)`** now calls
  hackrfpy (1.3.1): `encode_iq` to a temporary int8 file, `set_mode("tx")`
  (hackrfpy's own arming step and safety banner), `transmit(...)`. Three
  guards: `armed=False` refuses everything; `repeat=True` needs
  `max_duration`; IQ beyond the unit circle (the DAC's full scale) is refused
  rather than clipped. The tests drive it against a fake device and check the
  bytes and arguments handed to hackrfpy.
- **`cw_encode(text, samples_per_symbol)`**, new public API: the inverse of
  `cw_decode`, with standard timing (PARIS = 43 units plus the 7-unit word
  gap). Every character in the table round-trips through `cw_decode`.
- **`examples/cw_beacon.py`**: "VVV DE <call>" as MCW, a keyed 700 Hz tone on
  FM, 3 kHz deviation, 15 wpm, for a 2 m / 70 cm FM handheld. The default
  145.550 MHz is in the US 2 m "miscellaneous and experimental" segment. The
  radio is tuned 100 kHz above the signal, so the LO leak lands at
  145.650 MHz, in the same segment.
  - Keying and the carrier both ramp over 5 ms.
  - Built at 50 kHz and brought up to 2 Msps by `StreamingResampler` and
    `StreamingMixer` one second at a time; the self-check receives it the
    same way. Done whole-record, both steps peaked at 1.6 GB of float64
    temporaries; block-wise the run peaks at 0.6 GB.
  - Interpolation images: -67 dBc at +-50 kHz, -80 dBc at +-100 kHz.
  - The self-check decodes the transmitted IQ back to the text before
    anything is keyed.
- **`examples/ble_beacon.py`**: an ADV_NONCONN_IND on channel 37 with the
  name as its Complete Local Name. Packet layer written from the Core
  Specification (Vol 6, Part B):
  - The CRC-24 matches scapy's `BTLE.compute_crc` on 43 random PDUs.
  - The whitening matches the per-channel table of the JiaoXianjun/BTLE
    HackRF transmitter on all 40 channels. Both sets of reference values are
    in `tests/test_ble_beacon.py`.
  - The library's `whiten()` (a Fibonacci LFSR) reproduces BLE whitening
    only with the reversed taps (7, 3) and a per-channel seed that needs the
    BLE register to compute, so the example keeps its own spec-literal LFSR.
  - GFSK at BT 0.5 and h 0.5 through `gfsk_modulate`, with 2 us carrier ramps.
    The radio is tuned 1 MHz above the channel.
  - The self-check receives it with `fsk_demod` + `sample_symbols`, and still
    decodes with a 50 kHz frequency error and noise added.
  - Writing the tests found a parser crash on a corrupted packet (garbage
    AdvData lengths); the parser is now bounded.
- Both beacons dry-run in CI (`test_examples_run`) and refuse an unbounded
  run.
- **On-air results** (later the same day):
  - `cw_beacon.py --call KY4ZR --transmit` was heard on a 2 m FM handheld,
    with good audio; the WAV from the dry run sounds the same.
  - `ble_beacon.py --name KY4ZR --transmit` was seen by a phone's scanner
    with every advertised field intact. The phone checks CRC-24 and the
    whitening, so the packet arrived bit-exact.
  - That is the transmit path's first on-air confirmation, through two
    independent receivers.
- **Ctrl-C took 30 s or more to stop either beacon (Windows).** hackrfpy runs
  a time-bounded transmit as `proc.communicate(timeout=max_duration)` with
  `hackrf_transfer` in its own process group, and on Windows that wait does
  not see Ctrl-C until the timeout expires: 30 s and 60 s were the two
  defaults. `HackRFSink` now asks hackrfpy for its open-ended handle and
  bounds the loop itself, sleeping in 0.1 s steps (`time.sleep` is
  interruptible on every OS). The handle is stopped on the deadline, on
  Ctrl-C or on any error, and the interrupt is re-raised; the beacons then
  print "stopped" and exit 130. The handle also brings hackrfpy's OS
  dead-man and exit hook. hackrfpy's warning about an open-ended repeat is
  filtered for that one call only.
  - On Linux, a real child process stopped 0.30 s after a SIGINT.
  - The root cause is in hackrfpy's timed mode and is worth fixing there
    too, so any hackrfpy caller gets a prompt Ctrl-C.

## 2026-12-27 — Pre-1.0 audit: duplicated code, redundant tests; version 1.0.0

**Library.** A clone scan found almost no copied text (only the intentional
`__all__` re-export lists). Six places repeated a computation in different
words; each now has one implementation, with outputs checked against a
before-and-after fingerprint (identical, bar one dB reading in the 11th
decimal place):
- `measure.py`: `fm_pilot_excess_db` and `estimate_fm_cfo` each carried the
  same FM channelizer (lowpass at 120 kHz, decimate to ~500 kS/s) and an
  inline phase discriminator. Now one private `_fm_channel` and
  `instantaneous_frequency`.
- `capture_health` and `estimate_cfo` hand-rolled the averaged periodogram
  that `psd()` computes; they now call it.
- The analytic signal (Hilbert by FFT) was written twice, in
  `fm_stereo_decode` and `ssb_modulate`; now `core.util.analytic_signal`,
  tested against `scipy.signal.hilbert` at odd and even lengths.
- Four string options were checked by hand instead of `_validate.one_of`.
  `ssb_demod` accepted "USB" while `ssb_modulate` refused it; both now take
  lowercase only, like every other string option.
- The `_get_window` alias and a comment claiming de-emphasis was the only
  runtime use of scipy filtering are gone.

**Tests.** Two independent reviews read every test against its neighbours.
Each claimed duplicate was confirmed by reading both tests, and the
reorganisation was checked against line-and-branch coverage:
- About 60 tests deleted as exact duplicates or subsumed by a stronger test.
  A few lines unique to them (dtype checks, RRC symmetry, an empty-input
  case) were folded into the test that stayed.
- About 150 tests moved from grab-bag files into the file for the module
  they test. `test_core_edges`, `test_dsp_additions`,
  `test_stream_sources_edges`, `test_io_link_edges` and `test_promoted` are
  gone. New: `test_coding`, `test_equalize`, `test_iq_correction`,
  `test_squelch`. `test_detect_extra` is now `test_bursts_and_cfo` and
  `test_collection_fixes` is now `test_collect_dev_data`. `test_regressions`
  keeps its one-pinned-defect-per-test contract; only its tests without a
  pinned defect moved.
- Shared test helpers: eleven local copies of tone and noise generators now
  use `tests/helpers/signals.py`, which gained `awgn`, `level_db`,
  `fm_station` and `bytes_modulate`/`bytes_demodulate`. Ten copies of the
  load-a-script-by-path code are one `tests/helpers/scripts.load_script`.
- Coverage after: 74 missed lines and 76 missed branches, against 75 and 77
  before. Nothing that was covered stopped being covered.
- Weak or wrong tests fixed:
  - the truncated-frame test computed the sync length as 128 bits and
    passed only because the error cancelled;
  - `estimate_symbol_rate`'s results were unpacked in the wrong order;
  - the CRC test only checked that CRC is deterministic; it now checks the
    published CRC-16/CCITT-FALSE value 0x29B1;
  - a `pytest.raises` block raised its own `ValueError`;
  - the CW word-gap test accepted any spacing; it now pins "EE E";
  - the symbol-sync CSV test only counted lines; it now checks the header
    and one row per symbol;
  - the FileSource protocol test never checked FileSource;
  - two pilot tests returned at an earlier guard than the branch they named;
  - the DSSS processing-gain test checked 3 symbols, with roughly 75 % odds
    of passing; it now checks chip and symbol error rates against
    Q(1/sigma) and Q(sqrt(7)/sigma) over 4000 symbols;
  - occupied-bandwidth, spectrogram-timing and in-memory FileSource tests
    were made exact. The FileSource test was shown to fail when the
    in-memory path is disabled.

**Also in this change.** The code half of the 2026-12-27 captures change had
not landed (the docs had): `fetch_sample_data.py` still pointed at a
`v0.3.0-captures` release. It is applied here, with its tests and the
`bench_session` flat-band diagnostics. The Code of Conduct links are removed
along with the file.

**Version 1.0.0.** CHANGELOG defines the public API (the `__all__` of
`sdr_dsp` and its subpackages) and the semver promise. The "pre-1.0" wording
is gone from the READMEs and CONTRIBUTING. The PyPI classifier stays
"4 - Beta": the transmit path has still not been run over a real channel.
(It has since: see the transmit entry above.)

## 2026-12-27 — Repository README: usage examples and figures

- The repository `README.md` (the GitHub landing page) now has the badges
  and layout of hackrfpy's README (table of contents, FAQs, References,
  Licensing), a plain-text "How it fits together" diagram, three figures
  and six usage examples: hearing a station, checking a capture, a QPSK receive
  chain, sending a packet, streaming, and error correction. Each example
  was run on its own from `sdr_dsp/`; the printed results in the comments
  are what it prints.
- The figures are in `docs/images/` and come from
  `sdr_dsp/tools/make_readme_figures.py`
  (`uv run --extra plotting python tools/make_readme_figures.py`):
  - the sample FM capture's spectrum and its demodulated composite;
  - a QPSK constellation before and after `symbol_sync` and
    `carrier_recovery`;
  - measured bit error rates for QPSK, DQPSK, 8-PSK and 16-QAM against
    the closed-form curves. Points are drawn only where at least 30 errors
    are expected.
- The Status section now says how the digital schemes are validated (held
  to theory, chain tested through the channel simulator).
- `sdr_dsp/README.md`, the PyPI description, gets the same badges, the
  diagram and the six examples, with every link absolute (PyPI does not
  resolve relative links) and no images. "What's in the box" now lists the
  modules added since it was written: IIR filters, equalizers, PLL, squelch,
  coding and FEC, BER tools and the streaming stages. `twine check` passes
  on the built wheel and sdist.

## 2026-12-27 — License GPL-2.0-or-later; pull requests open

- **License:** `GPL-2.0-only` becomes `GPL-2.0-or-later` (pyproject
  `license`, README, CONTRIBUTING). The copyleft is unchanged. "Or later"
  lets sdr_dsp be combined with GPL-3.0 software, GNU Radio among it, which
  a GPL-2.0-only library cannot be. The `LICENSE` files keep the
  version 2 text unchanged; the "or later" is stated in the package
  metadata, the README and CONTRIBUTING, which is the usual arrangement.
- **Contributions:** pull requests are now accepted.
  - Small fixes go straight in; anything bigger is discussed in an issue
    first.
  - One change per PR, with a test for code changes; CI's checks are run
    before opening it.
  - No CLA and no sign-off: contributions come in under the project's own
    license. That is stated in CONTRIBUTING and ticked in the new PR
    template.
- CODE_OF_CONDUCT, docs/README.md and the README links no longer say PRs
  are closed.

## 2026-12-26 — Raw captures come from hackrfpy's repository; bench station failures explain themselves

**Where the 8 Msps captures live.** The two 80 MB recordings in
`sample_data/hackrf_one/` (98.1 and 103.7 MHz) were going to be published as
a release on this repository. They are the same recordings hackrfpy already
keeps in its repository (`hackrfpy/tests/fm_reference/`). So
`tools/fetch_sample_data.py` now downloads them from there instead, pinned to
tag V1.3.0 (commit fe5c96f), and this repository never carries them. Binaries
committed to git stay in every clone's history even after deletion, so this
keeps sdr_dsp's clones small for good.

- Both files at that tag were downloaded through the script and verified
  against the sidecars' sha256: byte-identical. They are plain git blobs
  (not LFS), served as raw files.
- The sidecar hashes, not the tag, guarantee the bytes: a moved tag or a
  changed file is refused, not installed.
- `--release` is replaced by `--ref` (a hackrfpy tag or commit);
  `--base-url` still points anywhere, including `file://` mirrors.
- Downloads are now installed with 0644 permissions (mkstemp's 0600 was
  carried over before).
- Notes added to README.md, sdr_dsp/README.md, sample_data/README.md
  (with a manual-download path), the reference doc and the release workflow
  comment. There is no longer a "v0.3.0-captures" release to create.

**Bench station failures.** A run on 2026-12-26 stopped at "95.10 MHz is not
received", where two days earlier 95.1 MHz gave a +50 dB pilot. The report
held nothing more, so there was no telling a weak station from a dead
antenna. The failure now records:

- the station's measured pilot and the gains it was measured at;
- the band sweep's floor and peak;
- the strongest stations the sweep did find.

A sweep with nothing more than 10 dB above its floor says to check the
antenna and that nothing else has the board.

## 2026-12-24 — Test audit: mutation testing the DSP core

Question asked: do the tests check what the code is SUPPOSED to do, or were
they written around what it does? Method: mutation testing. Small bugs were
injected one at a time into the 37 DSP modules (core/ and stream/; not
gain_search, link, io, sources or sinks): a flipped operator, a changed
constant or comparison, np.abs swapped for np.real. 3,080 mutants in all.
Each ran against the tests that execute its line, from per-test coverage. A
mutant no test notices marks a test that cannot see that bug. Slow tool and
example tests were left out of the runs, so a function that only an example
checks counts as unchecked.

**Starting point (the suite as of patch 10):**

- 1,607 killed, 859 survived, 454 never executed by any test. Of those 454,
  159 were module-level tables, which coverage cannot attribute to a test;
  run separately, 139 of them were killed.
- Among mutants that ran, 65 % were caught.

**Where the suite was blind** (each now has a test against a derived or
published value, and was re-checked by re-applying the mutant):

- Loop dynamics. loop_bw and damping were never tied to what they promise:
  a loop 12 % wider, or beta 14 % off, passed every test. New tests:
  - the carrier loop's noise bandwidth: jitter gain 2*loop_bw, to 1 % at
    0.01 and 4.5 % at 0.05;
  - the type-2 ramp error R/beta, matched to 5 digits on the carrier loop
    and the PLL.
  The gain formula was copied three times (carrier_recovery, symbol_sync,
  pll); it is now one function, `_loop_gains`, so those tests cover all three.
- The channelizer:
  - channelize's filter width (bw*2 in place of bw/2 passed);
  - its decimation policy;
  - the causal bank's gain, rate and per-frame phase. The default bank
    takes a different code path, so its causal twin was barely run.
- The impairment forward model:
  - device CFO sign and scale;
  - the PA polynomial;
  - phase-noise variance and mean.
- Feature estimators: the evm_stats moments against scipy.stats,
  iq_image_ratio's exact value, estimate_iq_imbalance's accuracy, and the
  phase-noise estimator with a varying reference and with none.
- Demod details:
  - AM with the carrier out of phase;
  - SSB opposite-sideband rejection;
  - the DSB-SC BFO;
  - BPSK phase normalization;
  - the QPSK and 16-QAM decision points;
  - DSSS despread scale;
  - FSK smoothing with a non-zero threshold;
  - sample_symbols' centre phase and its active mask;
  - unterminated Viterbi decoding and its corrected count;
  - Manchester decoding at either chip offset.
- Measurement:
  - capture_health peak (on Q and on negative rails);
  - channel_excess_db against a known in-band/annulus ratio;
  - occupied_bandwidth's inclusive count;
  - estimate_cfo at any tone phase (a tone at pi/2 exposed it);
  - find_bursts at the record edges and its automatic threshold.
- Framing: frames at every bit offset (scanning by 2 passed), the preamble,
  the 255-byte limit, and the sync word 0xE589. The sync word is now
  documented as part of the frame format and its autocorrelation is checked.
- Filters:
  - SOS group delay;
  - complex-tap responses;
  - Butterworth band edges at -3 dB;
  - real-notch width.
- Shaping and modulators:
  - rrc_taps' singular point t = 1/(4*beta), never reached before, checked
    by continuity and by RRC*RRC being zero-ISI;
  - GMSK's 99 % bandwidth against Murota & Hirade's table;
  - GFSK pulse symmetry;
  - non-Gray QPSK;
  - ssb_modulate amplitude.
- Each equalizer constellation, the CMA modulus, the squelch time constant
  and hang, the spectrogram axes, add_noise SNR on a non-constant signal,
  and apply_channel's phase-only and scale-only paths.

**Code defects found:** one. `to_db` cast its input to float before taking
the magnitude, so a complex value lost its imaginary part (to_db(0.5j) read
-200 dB, with only a numpy ComplexWarning). It now takes |x| first. In every
other case the code met the derived value as soon as a test asked; the
tests were weak, not the code. Docstrings also gained:
- bpsk_demod's `normalize_phase` and its 180 degree ambiguity;
- what cutoff_hz means for each IIR type (the stopband START for cheby2).

**My own tests from earlier today, found wanting:**

- The GFSK test was rewritten after it failed: the 99 % bandwidth turned
  out only 13 % narrower than FSK's, not 20 %. That is the published value,
  so the code was right and the threshold was mine. The test now asserts
  the published table.
- Several thresholds were picked by eye: the PLL, peak hold, Viterbi, the
  equalizer, the PA. Each now asserts a derived value. The Viterbi test, for
  example, now checks the K=7 union bound.
- One test asserted the library is BAD (FSK without channel_bw_hz is far
  from theory). It would fail the day someone improves it, so it is
  removed; the docstring keeps the measurement.
- My own derivations went wrong three times: the median of a minimum is
  (mu/N)*ln 2 (wrong sign), a mean's standard deviation (wrong by 10x), and
  where the lead-in symbol falls. Each was caught because the measurement
  disagreed, and each fix was checked against the measurement, not the
  other way round.

**Final state:**

- About 2,100 mutants killed and about 590 survive; 78 % of the mutants
  that run are caught.
- The survivors were all reviewed. 284 are mechanical: validation-boundary
  flips (126), exact-tie flips such as < vs <= (89), empty-input paths
  (31), message text (20) and numerical floors (18).
- The rest are:
  - equivalent mutants, such as metric offsets in Viterbi,
    reshape(-1) vs (-2), 1/c = conj(c) for unit chips, angle of a scaled
    analytic signal, or a k-means start point;
  - tuning constants of heuristics, such as filter tap counts, stereo pilot
    windows, lock-detector windows, Morse timing margins and the random-draw
    ranges of virtual devices;
  - the AGC's undocumented start-up state.
  None is a behaviour the docs promise.

## 2026-12-24 — DSP baseline: every digital demod against theory; the gaps filled

The release was paused to check that the DSP itself is right, not just
self-consistent. Until now no test compared a demodulator with theory: each
passed its own noiseless round trip.

**Theory tests (tests/test_ber_theory.py, tests/test_dsp_reference.py).**
Each digital demod's BER in AWGN at two Eb/N0 points, required within
0.5 dB of the closed-form curve:

- On theory from the start: BPSK, QPSK, 8-PSK, 16-QAM, DBPSK, DQPSK. Also
  `psd`, which is identical to `scipy.signal.welch` and reads true noise
  density and full-scale tones correctly. The FIR designs meet spec
  (-6 dB at the cutoff, >50 dB stopband), and `fir_apply` matches `lfilter`.
- **OOK was 4-6 dB off.** `ook_slice`'s automatic threshold was the midpoint
  of the envelope's min and max, and the max is a noise peak (BER 1.4e-2 at
  12 dB, theory 1.8e-4). It now sits between the two cluster means (1-D
  k-means, `core/demod/_levels.py`) and is on theory. `nask_slice` (min..max
  spread) and `fsk_demod_nlevel` (2nd-98th percentile spread) had the same
  flaw and the same fix.
- **FSK was ~6 dB off** (6e-3 at 14 dB, theory 2e-6), with or without
  smoothing. Averaging instantaneous frequency over a symbol only uses the
  phase at its two ends, so the noise of the full sample rate goes straight
  through. Smoothing the lag product before the angle didn't help either. A
  noncoherent correlator was on theory, and so was the existing
  discriminator once the IQ is lowpassed to Carson's bandwidth. That is the
  fix: `fsk_demod(..., channel_bw_hz=)`, also on `fsk_demod_nlevel`. The
  examples that run FSK in noise now pass it, and `fsk_decoder.py` measures
  it with `occupied_bandwidth`.
- **Full receive chain** (RRC at 4 sps, fractional timing offset, CFO and
  phase, matched filter, Gardner, Costas): 0.2-0.5 dB from theory. That is
  the timing loop's jitter at loop_bw 0.01 (0.05 dB at 0.002; ideal sampling
  is on theory). BPSK at 3 dB Eb/N0 slipped a symbol 4 times in 200k at 0.01,
  never at 0.005. Both numbers are now in `symbol_sync`'s docstring.

All four OOK/FSK/level tests fail on the previous code.

**Added**, each tested against a measured property, not just a round trip
(tests/test_dsp_additions.py):

- Filters: `design_bandstop`; `design_iir` (Butterworth, Chebyshev I/II,
  elliptic, Bessel, as SOS); `iir_apply`, `iir_apply_zero_phase` and
  `StreamingIIR` (bit-exact with the whole-record call); a complex
  single-frequency `notch` (removes +f only, the mirror untouched to 0.1 dB;
  >40 dB rejection; -3 dB at +/- bw/2); `frequency_response` with group delay.
- `correct_iq_imbalance`: the exact inverse for a known imbalance, or blind.
  The blind version takes the root of E[y^2] = 0, which works at any carrier
  phase: a tone's image goes from -25 dB to below -60 dB.
- `lms_equalize` (normalized LMS, trained then decision-directed) and
  `cma_equalize`. 16-QAM through a 4-tap multipath channel: 5+ % BER
  unequalized, < 1e-3 equalized.
- Coding: Manchester (802.3 and Thomas, finds the chip offset), differential,
  Hamming(7,4), the K=7 (171,133) convolutional code with hard and soft
  Viterbi (4 dB Eb/N0: soft < 1e-3, uncoded 1.25e-2), LFSR sequences
  (reproduces the 802.11 scrambler sequence), whitening, self-synchronizing
  scrambling.
- Modulators for every demod that lacked one: 8-PSK, 16-QAM, DBPSK, DQPSK,
  M-ASK, M-FSK, plus GFSK (Gaussian taps; >15 dB less out-of-band power than
  FSK) and MSK. They match the theory tests' independent reference mappers.
- `bit_error_rate` (finds shift and inversion) and `ber_theory`.
- `squelch` (vectorized hysteresis and hang).
- Resampling: `resample_fractional` (cubic Farrow; < -50 dB error for content
  below fs/8, antialiased when decimating) and `cic_decimate` (unity DC,
  >100 dB null at the output-rate alias, the textbook -2.7 dB droop at
  1/4 of the output rate).
- `psd(average="max"|"min"|"median")`.
- `pll`: locks to a tone, tracks a chirp with < 0.05 rad standing error.

The version stays 0.3.0: nothing has been published, so the first release
simply includes all of it.

## 2026-12-24 — Second bench session: the fixes hold; two bench-tool measurements fixed

`bench_session.py --station 95.1e6 --antenna-off` with patch 8 applied:

- **Gain search:** it now picks LNA 40 / VGA 8 / amp on for 95.1 MHz, with
  the ADC driven (45 counts in the grid's amp point), not the starved pick.
- **Quiet search:** it found 76.25 MHz (channel +0.8 dB, image rejection
  -48 dB). With that frequency the no-antenna check could finally compare:
  floor -46.2 dBFS without the antenna, and the antenna adds 8.3 dB of
  noise.
- **Live:** 20 s, 0 overruns, pilot +26.5 dB, RDS +20.5 dB.
- **The VGA threshold holds.** On 97.9 MHz the pilot rises steeply with
  VGA up to ~12-20 counts (+10 dB at 2 counts, +34 dB at 12, +36 at 20),
  then flattens (+0.4 dB from 39 to 79 counts). The 95.1 MHz series still
  gains +2 dB between 16 and 61 counts, which is why `SCORE_MIN_COUNTS`
  is a floor and the level walk still runs afterwards. On weak 97.1 MHz the
  pilot is flat (11-13 dB) from LNA 16 to 40 and across VGA: what limits it
  is the antenna's own noise, not the receiver's.

The bench tool still measured two things wrongly:

- `check_live` fed the chain hackrfpy's raw 2,518-sample pieces. It
  therefore still reported 63 % load, and flagged 1,120 "late" 1.3 ms
  pieces, which the pipe absorbs (0 overruns). The chain now gets 0.125 s
  blocks through a new `examples/hackrf_capture.reblock()`, the same
  re-blocking `HackRFCapture` uses. The pipe piece count is still
  reported, and single slow blocks are only noted.
- The gain grid was centred on the search's gain. For 95.1 MHz that was
  VGA 8 with the amp on, so the amp-off LNA series sat at 2-9 counts: all
  of its points were unusable, and the report printed "LNA None". The grid
  now walks the VGA to ~45 counts first (`drive_vga`). Its LNA and amp
  points hold the total gain (the amp is ~14 dB in both runs), so the ADC
  level stays put and only the front end changes.

## 2026-12-23 — First bench session: gain search, live chain and quiet search fixed

`tools/bench_session.py --station 95.1e6 --antenna-off --ism433` on the
Windows bench (hackrfpy 1.3.1). What it measured, and what it changed:

- **The gain search scored front ends with a starved ADC.** Its premise is
  that the VGA does not change SNR. The grid says that holds only once the
  ADC is driven: on 97.9 MHz at LNA 32 the pilot read +9 dB at VGA 6
  (3 counts), +35 dB at VGA 24 (10 counts), +37 dB at VGA 42 (65 counts).
  Above ~20 counts the premise holds (97.9 MHz: +0.6 dB across VGA 36-42;
  99.7 MHz: +0.2 dB across VGA 56-62), and LNA and amp do what the model
  says (99.7 MHz: +19.6 dB from LNA 0 to 24 at VGA 62; the amp +22 dB).
  But stage 1 scored every LNA/amp combination at VGA 0, 2-3 counts, where
  all of them read as noise; ties then went to the least gain. 99.7 MHz got
  LNA 8 / VGA 62 and a +2 dB pilot, where LNA 24 gives +20 dB. Each front
  end is now scored with the level stage raised until the ADC sees at least
  `SCORE_MIN_COUNTS` (20), carried from one combination to the next so it
  usually costs one probe, and the level walk starts from the winner's
  level. The test mocks never rounded to int8, so none of them could show
  this; `StarvedADCRadio` does, and its two tests fail on the old search.
  On it the search now lands within 0.5 dB of the best attainable pilot at
  every signal level (about 18 probes, was about 15).
- **The live path came in ~2,500-sample pieces.** hackrfpy's `blocks()`
  yields each pipe read as it arrives (15,858 pieces in 20 s), not
  `read_samples` blocks. Two consequences in sdr_dsp: `FMStream` dropped the
  remainder of every piece not divisible by its decimation (about 15,000
  small losses; on this recording the audio was unaffected beyond a 0.08 %
  timing slip), and the per-call overhead used 64 % of real time.
  `FMStream` now carries the remainder (any chunking gives the same audio,
  tested), and `HackRFCapture.blocks()` re-blocks to its `block_size`.
- **Quiet search:** every candidate carried a narrow line 15-20 dB up. The
  no-antenna capture shows the same at 96.0 MHz (+18.6 dB), so these are
  the receiver's own spurs. Candidates are now judged on broadband channel
  energy (`quiet_enough`); by that, 96.15 MHz (+1.1 dB, pilot +0.7 dB) from
  this run qualifies.
- **The live chain itself is clean:** 20 s streamed with 0 overruns and the
  newline repair active (537 KB removed); pilot +29 dB, L-R +15.7 dB, RDS
  +23.2 dB, side/mono 0.47, pilot phase rms 0.076 rad (tuned centred, so the
  DC spike sits in the channel).
- **No antenna:** floor -42.7 dBFS at the station's gain, pilot gone.
- **Script fixes:** reports are written as UTF-8 (report.md came back in
  cp1252 from Windows); live blocks are timed against their own length;
  the board name no longer shows hackrf_info's ID ("2 (HackRF One)"); the
  gain-grid summary counts only points at 20+ counts.
- 433 MHz: nothing heard, as expected with an FM antenna.

## 2026-12-23 — `tools/bench_session.py`; the hardware smoke test passes on 95.1 MHz

With `SDR_DSP_TEST_FM_HZ=95.1e6` all six hardware smoke tests passed on the
Windows bench: board detection, the live `blocks()` stream, ADC health, the
stereo pilot, broadcast audio through the streaming chain, and pipe = file.

`tools/bench_session.py` collects what is still unmeasured, receive-only:
- *live_stream:* N s of `open_receiver().blocks()` through
  `live_fm_listen.FMStream` in real time, to `live_mono.wav`, timing every
  block against its duration; the first seconds of raw IQ are decoded by
  `fm_receiver.py --stereo` to `stereo.wav`, with pilot / L-R / 57 kHz levels,
  side/mono and pilot phase continuity (`composite_report`; on the shipped
  103.7 MHz capture: pilot +16.9 dB, L-R +5.4 dB, side/mono 0.44).
- *gain_model:* pilot excess over an LNA / VGA / amp grid centred on each
  station's own working gain, on up to three received stations of
  different strengths: the check of the assumption `search_gain` rests on.
- *quiet:* candidates across 76-108 MHz, judged with the DC offset removed
  and the DC bins excluded (`channel_emptiness`). `capture_health` cannot
  call a HackRF frequency empty: its LO leakage sits in the centre channel
  and reads as a carrier (it passed an empty 103.7 MHz on the bench, and
  "ok" on every empty simulated candidate).
- *antenna_off* and *ism433*, opt-in with prompts: the receiver's own noise
  floor, and a real 433.92 MHz remote burst (OOK pulses merged into key
  presses, with a symbol-rate estimate).

## 2026-12-23 — First run of `tests/test_hardware_rx_smoke.py` on a board

Windows, HackRF One, run without `SDR_DSP_TEST_FM_HZ`, so at the default
103.7 MHz, which is not receivable there. Board detection, the
`HackRFCapture.blocks()` stream (its first live run: complex64, in range, the
requested length) and `capture_health` at 32/28 passed. The pilot test
failed correctly (+0.7 dB: no station). Two tests misreported the missing
station: the streaming-audio test failed on demodulated noise (-15 dB
"tilt"), and the pipe-vs-file test passed by comparing noise with noise.
Both now depend on a `station` fixture that skips them, naming the fix, when
the file capture has no pilot, so a missing station shows as one failure.
Checked offline with noise and with the 103.7 MHz recording standing in for
the board: noise gives the pilot failure plus two skips, the recording passes
all six. The docstring's "hackrfpy 1.1.0 collection defaults" now says
RECOMMENDED_* gains and shows the PowerShell line for the station.

## 2026-12-23 — `docs/TODO.md` removed

The list had drifted from the code, so it is gone rather than maintained;
open work lives in the issue tracker. Its references were updated (the docs
index, the hardware-report issue template, one test message). Two known
limitations it held that no other doc stated moved to where a user meets
them: `LoopDiagnostics.locked` now says a loop settles on noise too, and
`search_gain` says its gain model is checked on FM at one location only.
`make_synthetic_sample.py` says its 57 kHz carrier is not decodable RDS. The
rest were already documented (`MODULATIONS.md`, the `snr_db` and
`Pipeline.run` docstrings, `CONTRIBUTING.md`) or are now enforced (hackrfpy
>= 1.3.1). Older entries below still mention the file; they are history.

## 2026-12-23 — hackrfpy 1.3.0: diagnostics move onto its API; Windows cause corrected

hackrfpy 1.3.0 (now the minimum) adds `buffer_stats=True` on every receive
path, `last_transfer_stats` / `PersistentReceiver.transfer_stats`, a public
`parse_transfer_stats`, and a repair for the Windows pipe corruption, which
turned out to be text-mode stdout in hackrf_transfer (0x0A -> 0x0D 0x0A,
swapping I/Q), not dropped samples.

- `tools/hackrf_diagnostics.py` no longer runs hackrf_transfer itself or
  parses its stderr. Every capture goes through hackrfpy with
  `buffer_stats=True`; the capture-path check compares `capture()` to a file,
  `capture_array()` and `open_receiver()` and reports hackrfpy's newline
  repair per path. Two reasons beyond tidiness: the raw `-r -` pipe it read
  would itself be text-mode damaged on Windows, and its old "tools without
  -B" fallback was wrong (hackrf_transfer answers an unknown option with
  usage on stdout and exit 0; hackrfpy probes `-h` instead).
- The fake hackrf_transfer in the tests now answers `-h`, prints its
  statistics on Ctrl-C as the real tool does, and can apply text-mode
  translation; a test runs the real hackrfpy repair against it.
- The September explanation is corrected where it was repeated:
  `sources/probe.py` (module docstring), `fm_band_explorer.py`,
  `diagnose_rate.py`, two test docstrings, TODO.md, and the 2026-09-20 entry
  here. Probes stay file-backed.

**First real run (Windows 10, hackrf-tools git-b1dbb47, firmware 2024.02.1).**
- *The repair works on real hardware.* Both pipe paths reported newline
  translation and hackrfpy removed it (2.9 KB at 2 Msps, ~43 KB at 8 Msps).
  The repaired captures match the file capture: the same DC offset
  (+1.26-1.38j counts), spectrum correlation 0.84 / 0.94 against 0.10 / 0.17
  for its mirror, image rejection -46 to -48 dB on every path.
- *Overruns are real on this host.* 563 at 20 Msps through the file path,
  and one at 8 Msps through `open_receiver()`; 2-10 Msps file captures were
  clean. hackrf_info warns of two other devices on the same USB bus.
- *The board itself is good:* I/Q imbalance -0.005 dB / -0.35 deg, image
  rejection -50 dB, DC 1.5 dB under the noise at 32/28. Spurs at +500.0 kHz
  and -957.5 kHz from the LO.
- *103.7 MHz is not on the air at that location* (pilot ~0 dB). A 20 Msps
  snapshot from the same run shows 95.1 MHz (pilot +25.8 dB in 50 ms),
  106.1 (+21.2), 101.3 (+18.9), 101.9 (+15.0) and 97.5 (+13.1).

**Fixed from that run:**
- *Station finding missed off-centre stations.* Preflight swept with
  hackrf_sweep's default 1 MHz bins and 16/20 gains, then scored each
  candidate at its bin centre: 95.1 MHz was scored at 95.5, 400 kHz off,
  and rejected. Sweeps now use 100 kHz bins at 32/28
  (`preflight_collection.sweep_band`, also in the band explorer and both
  collectors' sweep CSVs), and `score_station` finds the carrier before
  scoring it (`refine_station`). The simulated radio had always swept at
  100 kHz, which is why no test caught it.
- *Station checks ran with no station.* A named station that is not
  received now fails the band check, lists what is receivable with a
  `--station` to rerun with, and skips frequency accuracy, drift, station
  I/Q orientation and pilot comparisons (the run had reported a
  "-135 Hz drift" measured on noise).
- *Pipe paths are now compared to the file capture without a station*
  (`compare_to_reference`: spectrum vs its mirror, plus the DC offset). On a
  recreated unrepaired stream from this run it reads "different"; a swapped
  one reads "mirrored".
- The tool's final partial-second throughput line (e.g. "20.4 MB/s" at
  2 Msps) is no longer listed as a rate.

**Second run, on 95.1 MHz (same host; hackrfpy 1.3.0).**
- *Every capture path agrees on a real station.* At 2, 8 and 10 Msps,
  3 s each: pilot +44 to +50 dB on all paths, pilot phase rms 0.008-0.012
  rad, I/Q correct by +34 to +36 dB, and both pipe paths match the file
  capture (spectrum corr 0.98-0.99, mirror -0.20 to +0.02) after hackrfpy
  removed 50-290 KB of inserted bytes.
- *Frequency:* LO +5.54 ppm, sample clock +6.58 ppm (carrier offset
  -527 Hz). They agree within 1.04 ppm, as one crystal should. Drift over
  the session +43.9 Hz (-0.46 ppm) as the board warmed.
- *20 Msps loses samples on this host* (144 overruns this time, 563 before);
  the pilot phase rms rose from 0.01 to 1.6 rad on that capture, the first
  real confirmation that the measure sees lost samples.
- *`open_receiver()` showed one overrun at 8 and at 10 Msps* while its
  samples matched the file capture. Its count covers the child's whole
  life, including the gap between the last `read()` and `close()`, when
  nothing reads the pipe. The capture-path check now reports such a count
  as a warning when the samples read are clean, and as a failure otherwise.
- *The reference recording is good:* `station_reference_2Msps.iq` (2 s,
  native 2 Msps, station at -300 kHz) has a +46.3 dB pilot, 77/128 counts,
  no clipping, and decodes in stereo (pilot +49.7 dB).
- No quiet frequency was verified: the only candidate (113.11 MHz) was
  above the band.

**Fixed from the second run:**
- Preflight scored sweep rows past the top of the band: hackrf_sweep
  returns whole tuning steps (up to 128 MHz here), which put a 119.8 MHz
  airband carrier among the FM candidates and a VOR channel up as "quiet".
  The sweep is now cut to the requested span.
- The quiet search verified one candidate and gave up; it now tries up to
  three, each kept clear of those already rejected.
- `--tune -250e3` in the FM and AM receivers' usage text fails: argparse
  reads "-250e3" as a flag (plain "-1500" works). The examples now show
  `--tune=-250e3`.

**hackrfpy 1.3.1 (from the repo; not yet on PyPI).** Its suite passes (380,
34 hardware skips), and sdr_dsp's hackrfpy-facing tests pass against it.
Fed translated streams cut from this run's real bytes, 1.3.0 left those
with 1-7 0x0A bytes corrupted (+1 to +7 bytes) and 1.3.1 restores all of
them exactly. Published the same evening (tag V1.3.1; the PyPI wheel is
identical to the tagged source); sdr_dsp now requires `hackrfpy>=1.3.1`,
and so does `tools/hackrf_diagnostics.py`.

## 2026-12-17 — `tools/hackrf_diagnostics.py`: one session that measures the board

A receive-only script that measures a HackRF One end to end and writes
`report.json`, `report.md`, short SigMF-tagged ci8 snippets and a zip to send
back. Checks: environment (tools, firmware, serial, hackrf_info's warnings),
band and station (reuses preflight), gain ladder, rate ladder (2-20 Msps),
capture paths, frequency accuracy, quiet-frequency noise/DC/I-Q/spurs, and
start/end repeatability.

Design points, each measured before it was kept:

- **Lost samples come from the board's own counter.** `hackrf_transfer -B`
  reports overruns (the board's buffer filled before the host read it).
  hackrfpy 1.2 neither passes `-B` nor returns stderr from its stream paths,
  so the raw rows run hackrf_transfer directly (resolved through hackrfpy).
  Blind detection was tried and rejected: on the shipped 103.7 MHz capture a
  discriminator-spike count read 191 events on clean audio, and a pilot-phase
  step detector missed gaps that are whole pilot cycles. The pilot phase rms
  is kept only as a hint for paths with no counter (0.13 rad clean, 0.38 with
  20-sample gaps, 2.6 with 1000-sample gaps).
- **Station captures are tuned off-centre** (+/-300 kHz, on the side whose
  mirror the sweep shows empty), so the DC spike stays out of the channel and
  swapped I/Q shows up as the station on the wrong side.
- **LO and sample-clock errors are measured separately** (carrier offset,
  19 kHz pilot frequency); one crystal drives both, so agreement is the check.
  The simulator's 7 ppm comes back as 7.00 / 7.00.
- `preflight_collection.run_preflight` now records its chosen station as
  `report["best"]`, so callers use its choice instead of re-ranking.

Tests drive it three ways: unit tests of the measures (including on the real
capture), whole sessions on the simulated radio, and whole sessions against
fake `hackrf_info` / `hackrf_transfer` binaries through the real hackrfpy, so
the `-B` parsing, the overrun verdicts, a swapped pipe and tools without `-B`
are all exercised without a board.

## 2026-12-16 — Examples and tools reviewed line by line; docs fact-checked

Every example and tool was read and, where it runs without a radio, run. The
docs were checked against the code. Fixes, most important first:

- **Two tools could overwrite the curated sample data.**
  `examples/collect_sample_data.py` recorded into `sample_data/` by default,
  replacing `fm_2Msps.iq` (the reference the real-data tests are pinned to)
  and its README. It now writes to `./captures/` (`--out-dir`).
  `tools/promote_to_sample_data.py` replaced existing files, overwrote
  `manifest.json` with only that run's entries and regenerated the README
  every time. It now skips existing files unless `--overwrite`, merges the
  manifest, and rewrites the README only with `--write-readme`.
- **`tools/make_synthetic_sample.py`**: pre-emphasis had a DC gain of 0.22,
  so the pilot sat at ~30% of peak deviation, not the stated ~9%. Now unity
  gain at DC (pilot ~8.3%), with tests that measure the stated parameters.
- **`tools/preflight_collection.py`**: any failed health check counted as a
  verified quiet frequency, including a clipped one (`--simulate` "verified"
  a capture at 128/128). Quiet now means no_carrier, under_driven or a DC
  spike, checked at the chosen station's gain.
- **`tools/collect_dev_data.py`**: in data_5 the "reconnect the antenna"
  prompt came after `min_gain`, so that capture was recorded with the
  antenna still off. The prompt now follows `antenna_disconnected`.
- **`examples/fm_receiver.py`**: decimated with `iq[::decim]` after a fixed
  201-tap filter, which let an adjacent station alias in at high capture
  rates (-27 dB at 20 Msps); now `decimate()` (-73 dB). `--audio-bw` (a half
  width, described as post-demod) is now `--channel-bw`, the full channel
  width, as everywhere else in the library. Same rename in `am_receiver.py`.
- **`examples/am_receiver.py`**: the stuck-DC health check fired on every AM
  station, because the tuned carrier is DC; switched off there.
- **`tools/diagnose_rate.py`** still used `capture_array` (the path that
  corrupts phase on Windows) and a short decimation filter; now the
  file-path probe and `decimate()`. `tools/import_reference_capture.py`
  also uses `decimate()` now (the shipped file is unchanged).
- **`tools/fetch_sample_data.py`** carries on past a sidecar without a hash or
  a mismatched download, reports it and exits 1 (was the TODO item).
- **`examples/two_station_link.py`**: replaying a window-4 log with the
  default `--window 1` delivered 1 of 4 messages and exited 0. The save hint
  now includes `--window`, and replay warns and exits 1 on a mismatch.
- Smaller: `fsk_decoder` dropped the last N-level symbol; `channel_sweep`
  sliced FSK per-sample, making it look worse than OOK; `cfo_demo`'s
  "measurement didn't touch the signal" check compared a copy made after the
  measurement; `live_pipeline_fm` slept inside the tap, so the profile blamed
  the meter; `dsb_sc_demo` reported a noise bin as a tone; `ook_decoder`
  computed unused edges and now trims idle; full-scale is 128 counts (not
  127) in every readout; `live_fm_listen` default station restored to
  98.5 MHz; HackRF TX sink comment now shows hackrfpy's real file-based
  transmit call; roadmap "Phase A-E" labels removed from examples, library
  docstrings and tests.
- `fm_band_explorer.py --simulate`, `sdr_adapter_template.py` and a
  two_station_link save/replay check now run in `tests/test_examples_run.py`.

Docs: the reference's scipy claim now names the one runtime use
(`lfilter` for de-emphasis); its Pipeline example uses the `Streaming*`
stages instead of the stateless lambdas `live_pipeline_fm` warns against;
§15/§16 subsections are numbered to match; the layer diagram matches the
imports; pcap conversion is marked as a design note; `sample_data/hackrf_one/`
is described. `EXAMPLES.md`, `MODULATIONS.md` (only FM is validated on real
data; `dsss_despread` returns one value per code period), the RTL-SDR snippet
in `ADDING_AN_SDR.md` (pyrtlsdr has no `read_bytes_stream`), the READMEs'
quickstart path, and `CONTRIBUTING.md` were corrected.

## 2026-12-13 — Pre-release cleanup: review fixes, simpler release, docs pruned

An earlier pass had written a changelog and a regression-test file describing
about 25 fixes that were never applied to the source: 111 of the new tests
failed. Each one was reproduced against the code and then fixed, so the tests
(now `tests/test_regressions.py`) pass.

Behaviour that changed:

- **`fm_stereo_decode`**: the 38 kHz reference was `cos(2 * pilot phase)`,
  which is in quadrature with the subcarrier of a standard broadcast (pilot
  sin(wt), L-R on sin(2wt); 47 CFR 73.322 / ITU-R BS.450). It is now
  `-sin(2 * pilot phase)`. On the shipped 103.7 MHz capture the side/mono rms
  ratio went from 0.20 to 0.45. The synthetic tests had built their multiplex
  cos/cos, so they agreed with the bug; they and
  `tools/make_synthetic_sample.py` now use the standard phase, and the
  real-capture test requires 0.3.
- **`symbol_sync`** samples from sample 0. It started one symbol in and
  dropped the first symbol of every burst (200 bits sent, 199 back).
- **`snr_db`** uses `add_noise`'s definition (total signal power over total
  noise power; in-band power less the noise under it) and round-trips to
  within 0.5 dB. It returned the in-band/out-of-band density ratio, which
  read 8 to 20 dB high. Returns `-inf` when nothing is above the floor.
- **`agc(mode="rms")`** smooths power and takes the root. It smoothed |x|,
  leaving noise-like signals about 1 dB above target. The carried loop state
  is now power in rms mode.
- **`estimate_cfo`** averages the spectrum over the whole input, not one FFT
  of the first 8192 samples.
- **`rrc_taps`** always returns an odd tap count, so there is a tap at t = 0.
- **`fir_apply_centered` / `pulse_shape`** return exactly `len(input)`
  samples (numpy's "same" returns the filter length for a short input).
- **`Pipeline.run` / `stream(max_blocks=N)`** pull exactly N blocks; they
  pulled N+1 and discarded one. A source of exactly N blocks is therefore
  treated as cut and is not flushed.
- **SigMF**: only known capture extensions are stripped from a name
  (`run.v1` and `run.v2` no longer collide); `save_iq` serializes the sidecar
  before writing anything and refuses `extra_global` keys it sets itself; a
  sidecar without `core:datatype` is an error, not ci8; `_le` types are read
  little-endian on any host.
- **Link**: `ARQ.send` rejects a message over 253 bytes
  (`MAX_MESSAGE_BYTES`) instead of queueing something that can never be
  sent. `LiveLink` with `carry_samples` no longer re-delivers a frame that
  sits in the carried tail (a stale ACK could acknowledge a new frame with
  the same sequence number). `EventLog` records `raw_hex` and `fed`, and
  `replay` uses them, so a replay matches the live run when the log holds
  frames the engine ignored.
- **Integer input** to `matched_filter`, `correlate`, `convolve`,
  `find_bursts` and `ook_envelope` is promoted to float64 (int8 arithmetic
  overflowed silently).
- **Validation**: every function taking `sample_rate` checks it (27 did
  not); `agc`/`AGC` constants; `spectrogram` `overlap`/`nfft`; `psd` window
  length; fractional `add_delay`; non-bit `sync` words; `normalize` mode;
  `StreamingFMDemod` scaling arguments; negative counts and block sizes in
  `load_iq`, `FileSource`, `ArraySource.read`; complex input to `deemphasis`
  and `write_wav`.
- Smaller: `cw_decode` no longer emits a space for leading or trailing
  silence; `LoopbackSink.transmit` stores a copy; `StreamingPSD` is in
  `stream.stages.__all__`; the `HackRFCapture` example adapter no longer
  opens a second receiver from `capture_array()` inside an open `with`;
  `cfo_demo.py` and the `correct_fm_cfo` docstring showed `frequency_shift`
  with its arguments in the wrong order.
- hackrfpy minimum raised from 1.1.0 to 1.2.0 (extras and dev group). 1.2.0
  fixes the dropped byte in `PersistentReceiver.blocks()` that swapped I and
  Q for the rest of a live stream; the stub test for it now always runs.

A second pass, reading `src/sdr_dsp` end to end, found these (each
reproduced first, each with a test in `tests/test_regressions.py`):

- **`search_gain_model` on a one-knob radio** (`rtlsdr_gain_model`) with a
  quality metric: the quality sweep forced the "level" knob to its minimum,
  but on a one-knob radio that is the knob being swept, so all 29 probes were
  taken at 0 dB and a good signal was reported `too_weak`. HackRF searches
  (separate VGA) were not affected.
- **`carrier_recovery` / `symbol_sync`** computed the per-sample lock trace
  even when no diagnostics were requested. It cost about 5x the loop itself
  (0.90 s -> 0.15 s for 100k samples of `carrier_recovery`). Output is
  unchanged.
- **Text files are read and written as UTF-8** (SigMF sidecars, event logs,
  calibrations). With the platform default (cp1252 on Windows) a non-ASCII
  sidecar description came back as mojibake.
- **Silence**: `occupied_bandwidth` of an all-zero record returned nearly the
  full span and `snr_db` about -170 dB, because `psd()` floors its output.
  They return 0.0 and `-inf`.
- **`write_wav`** truncated the sample rate (47999.99999 -> 47999); it rounds.
- **Complex FIR taps** were cast to float, dropping the imaginary part;
  `fir_apply`, `fir_apply_centered` and `StreamingFIR` raise `TypeError`.
- **`fm_stereo_decode`** raises below 106 kHz, where the 38 kHz subcarrier
  is not in the input; it used to return noise as the difference channel.
- **`Calibration.save`** serializes before opening the file;
  `compute_cal_offset` refuses an empty or all-zero reference (the offset
  was `inf`).
- Smaller: a window may be a plain list; `psd(nfft=2.7)` is an error, not
  2; `StreamingDeemphasis` refuses complex input and `StreamingMixer` a
  non-positive rate; `channelize` / `channelize_bank` name the bad argument
  (`channelize_bank` needs at least 2 channels); the feature estimators no
  longer emit numpy warnings on empty input; docstring errors in
  `estimate_fm_cfo` (`trim_hz`: pass 0, not None, to disable) and
  `qam16_demod`.

API consistency pass (same day), before the signatures are published:

- **Argument order is one rule everywhere**: signal first, `sample_rate`
  straight after it (first when there is no signal), frequencies after
  that. Reordered to fit: `design_lowpass(sample_rate, cutoff_hz)`,
  `design_highpass(sample_rate, cutoff_hz)`,
  `design_bandpass(sample_rate, low_hz, high_hz)`,
  `fsk_modulate(bits, sample_rate, samples_per_symbol, deviation_hz)`,
  `StreamingMixer(sample_rate, shift_hz)`,
  `StreamingFMDemod(sample_rate, deviation_hz)`,
  `apply_device_impairments(iq, sample_rate, device, carrier_hz)`, and the
  example adapters `HackRFCapture(sample_rate, center_freq)` /
  `HackRFSink(sample_rate, center_freq)`. File writers keep the path first
  (`write_wav(path, audio, sample_rate)`), the one documented exception.
  104 call sites were rewritten mechanically (AST, not regex) and
  `test_argument_order_is_uniform_across_the_library` now fails on any
  public signature that breaks the rule.
- **`channel_bw_hz` is the full channel width everywhere.** `capture_health`
  and `estimate_fm_cfo` took it as a half width while `channelize` took the
  full width; both now take the full width and halve it internally
  (`estimate_fm_cfo` default 100 kHz -> 200 kHz, same behaviour). Every
  caller's value was doubled, except `test_hardware_rx_smoke.py`, which was
  already passing a full width to the half-width parameter.
- **Delay compensation is the default, with a switch.** `channelize`
  filtered causally (output 100 input samples late) while `decimate` and
  `resample_poly` were compensated. `channelize`, `channelize_bank`,
  `decimate`, `interpolate` and `resample_poly` now all take
  `compensate_delay=True`; `False` gives the causal result. The compensated
  filter bank is a new code path (frame m centred on input sample m*decim,
  full mixer phase applied) and matches mix -> centred filter -> decimate to
  1e-7 for every N/decim/taps combination tested; the causal bank is the
  previous algorithm unchanged. The reference doc has a "Timing" table for
  every function.
- **`sources/probe.py` is device-agnostic.** It took a hackrfpy handle and
  HackRF gain names. It now takes any
  `capture_to_file(path, sample_rate, center_freq, num_samples, **settings)`
  callable, passes gain settings through by name, and takes the file loader
  and the logger names to quiet as parameters. `make_prober` returns the
  `probe(settings)` that `search_gain_model` wants. The HackRF version is
  the new `examples/hackrf_probe.py` (`hackrf_probe_capture`,
  `make_hackrf_prober`, and a runnable health check), used by the live
  examples. The collection tools have their own copy of the adapter in
  `tools/_hackrf.py`, imported as a sibling module, so `tools/` does not
  depend on `examples/` and nothing sets `sys.path`. A test checks both
  copies against the installed hackrfpy and against each other.

Release and docs:

- The changelog is one short entry for 0.3.0, the first published version.
  The 0.2.0 section and the "upgrading from 0.2.0" guide described releases
  nobody could have installed.
- `docs/RELEASING.md`, `tools/prepare_release.py`, `tools/smoke_wheel.py`
  and their tests are gone. Releasing is: set the version in
  `pyproject.toml`, add its changelog section, push a `vX.Y.Z` tag.
  `release.yml` checks the tag against the version, builds, and publishes.
- `docs/TODO.md` cut down to open work on this project.

## 2026-11-07 — Sept–Oct 2026 sessions, condensed from the retired root TODO.md

The root `TODO.md` was a session journal from the September 2026 review/repair
sessions; it has been retired and `docs/TODO.md` is the only TODO. Its open
items moved there; its completed items are condensed here so the record is not
lost. Patch numbers refer to the local patch series.

- **Hardware session (2026-09-20).** Preflight PASS at 106.5 MHz (pilot
  +27.7 dB) after the `capture_array` pipe-corruption fix (0008). Calibrate +
  full corpus: 17 captures, 15 clean; reference lna=40 vga=2 amp=on, pilot
  +23 to +30 dB. Gain-ladder "weak" tolerance at single-digit counts fixed in
  `collect_dev_data.judge_capture` (`max(2.5*target, target+3 counts)`), with
  synthetic no-hardware tests. Preflight hunts for a quiet frequency below
  87.5 MHz and blocks a below-band carrier as a quiet pick.
- **DSP features.** `fm_receiver.py` decimates to 250 kHz before demod (0011);
  `fsk_demod_nlevel(smooth_samples=)` and the 4-FSK example rewired to the
  library (0011); stereo decoder (0013); FM CFO estimate/correct, validated on
  the real 103.7 MHz capture (0017); `transmit_examples.py` + offline
  round-trip tests through the TXSink seam (0018). Phases A–C of the build
  plan done; what remains needs hardware.
- **Code quality.** Unused imports resolved per file (0010); the
  order-dependent global-RNG flake cured by an autouse seeding fixture (0012)
  and the real root cause (hash()-seeded fixtures) fixed (0014); legacy
  global-`np.random` tests migrated to `default_rng` (0014); mypy
  default-checks green and gated (0014); line endings normalized to LF
  (`.gitattributes` at the git root, `git add --renormalize .`); lint gate
  re-greened (0015).
- **Docs & infra.** Sub-8 Msps warning deduped at the logging layer (0016);
  CI workflow with the OS x Python matrix, ruff + mypy, hardware tests
  deselected, `PYTHONHASHSEED` pinned (0014); MODULARITY.md written (since
  merged into ADDING_AN_SDR.md); `[project.urls]` added. The once-untracked
  test files, `.github/`, and the TODO itself were confirmed tracked on main.

## 2026-10-24 — Oldest-deps CI leg: every dev dependency needs a lower bound

While preparing 0.2.0 the CI gained an `oldest-deps` leg that syncs with
`--resolution lowest-direct` to test the oldest numpy/scipy the project
claims to support. On its first run it also resolved every *unbounded* entry
in the dev group to the oldest release on PyPI -- it tried matplotlib 0.86.
Rule since then: every `[dependency-groups]` entry carries a lower bound
(the comment in `pyproject.toml` points here). Related earlier incident: a
plain `uv sync` removes extras that were not asked for, which is why the dev
group carries matplotlib/sounddevice/hackrfpy itself (2026-09-20 entry).

## 2026-09-25 — Gain search made device-agnostic: GainModel (patch 0022)

Lifted the HackRF-specific gain logic into a `GainModel` abstraction so auto-gain
works on any SDR, not just the HackRF One. `search_gain` is now a thin wrapper;
the engine underneath drives an arbitrary radio. Suite: 797 → 808 passed.

- **`GainStage` + `GainModel`** describe a radio's gain as named stages, each
  "frontend" (improves SNR: RF amp, LNA, a tuner's single gain) or "level"
  (sets ADC level after SNR: the HackRF VGA). Factories: `hackrf_gain_model()`
  (LNA + optional +14 dB amp + VGA) and `rtlsdr_gain_model()` (one gain knob,
  no separate level stage).
- **`search_gain_model(probe, model, quality=…)`** is the general engine: the
  same two-stage search (front end for SNR at minimum level, then walk the level
  stage for the ADC window) over any model. When a radio has no separate level
  stage, it walks the SNR-chosen knob itself rather than pretending a second knob
  exists -- the honest single-knob behavior.
- **`search_gain` is now a wrapper** over the engine with the HackRF model,
  keeping the `probe(lna, vga, amp)` signature and `{lna,vga,amp,…}` result
  unchanged; the 13 existing `test_gain_and_health` tests pass untouched, which
  is the fidelity proof.
- **The SNR-first guarantee now holds on a second radio.** New
  `tests/test_gain_model.py` (11 tests) drives a single-knob (RTL-SDR-like) mock
  tuner: it converges in-window on a decent antenna, reports `too_weak` on a
  DEAD antenna (does not bless amplified noise -- the whole point of the
  SNR-first design), reports `clipping` on overload, and stays on the gain grid.
  The same engine still enables the amp for a weak HackRF antenna.

Caveat: the single-knob path is validated against a mock tuner model, not a real
RTL-SDR (none on hand). A coarse gain grid can leave the level just shy of the
window near a boundary; the search reports that honestly rather than faking
success. This closes the one device-coupling the modularity docs called out --
RX, TX, and gain search are all radio-agnostic now.

## 2026-09-25 (earlier) — Modularity kit: prove the library isn't HackRF-locked (patch 0021)

Made device-independence concrete AND enforced, so "any SDR works" is a test
result rather than a claim. Suite: 785 → 797 passed.

- **`tests/test_modularity.py` (7 tests)** -- the guard with teeth. It AST-scans
  `src/sdr_dsp/` and FAILS if any core module imports a device SDK (hackrfpy,
  pyrtlsdr, SoapySDR, uhd, …); a deliberately smuggled `import hackrfpy` was
  confirmed to trip it. It also drives the full pipeline (PSD, pilot check) from
  a NON-HackRF source, so the structural guarantee is checked both ways.
- **`examples/sdr_adapter_template.py`** -- a copy-and-fill adapter (IQSource +
  guarded TXSink) with the four device-specific spots marked, sample-format
  normalization (cu8, the RTL-SDR wire format) as the worked example, and a
  built-in fake device so it self-demonstrates end to end with no hardware.
- **`docs/ADDING_AN_SDR.md`** -- the porting process and record: the steps, the
  normalization table, the "free vs. needs-work" split (RX/TX free; auto-gain
  WAS the one HackRF-shaped piece, since fixed in 0022), and a per-SDR
  porting-record table (HackRF + template filled, RTL-SDR stubbed to copy).
- **`docs/MODULARITY.md`** (written just before the kit) -- the HAL layer model
  (core / `IQSource`+`TXSink` Protocols / device adapter / hardware) with a
  diagram and the sample-format normalization table. (Merged into
  `ADDING_AN_SDR.md` 2026-11-07; the file no longer exists.)

## 2026-09-24 (later) — Typing gate tightened; py.typed made honest (patches 0019–0020)

The package ships `src/sdr_dsp/py.typed`, but the pyproject comment still claimed
it did not and kept the strict flags off. Corrected the record and took a real
step toward typed. Suite: 785 (unchanged); mypy now stricter.

- **`check_untyped_defs` enabled** in `[tool.mypy]` -- mypy now type-checks the
  BODIES of unannotated functions (catches real bugs without demanding
  signatures everywhere). Fixed the 10 issues it surfaced: empty-container
  annotations (`bits: list[int] = []` in psk/qam, deques in arq, dicts in
  drivers/pipeline), a `results` refactor in the pipeline (drop the `list|None`
  union that the append site couldn't prove safe), and int-casting the edge
  indices in `find_bursts` so the spans list is uniformly typed.
- **pyproject comment corrected**: py.typed IS shipped; the full strict
  disallow-untyped flags remain the per-module annotation campaign (~350 errors
  under `--strict` today), turned on as each module is annotated.
- **`[project.urls]`** (patch 0019): Homepage / Repository / Issues, now that
  the repo is public.

## 2026-09-24 — TX examples across the sink seam (patch 0018)

`examples/transmit_examples.py`: modulate the library's own schemes as framed
packets and key them through a `TXSink`, proving `demod(modulate(x)) == x` across
the device boundary in software. The last big no-hardware chunk before the
two-SDR bench test. Suite: 756 → 785 passed.

- **OOK / FSK / BPSK / QPSK, framed** (`build_frame` → modulate → sink → read
  back → demod → `find_frames`), all recovered with a valid CRC. Offline by
  default via `LoopbackSink`; the example self-checks (nonzero exit if any scheme
  fails to round-trip). `--sink hackrf` drives the guarded `HackRFSink` to the
  device seam and stops there -- the actual radiation is the bench step.
- **RX chains are the hardware-robust ones** from the demod docstrings and
  `two_station_link`: smoothed auto-threshold FSK, transition-phase symbol
  decimation via `sample_symbols`, guard-padded bursts. QPSK decimates at known
  symbol centers on the clean loopback (unknown-delay timing recovery is the
  Phase E two-SDR concern, noted in the code).
- **24 offline tests** (`test_transmit_examples.py`): every scheme × four
  payloads, `key_out` genuinely drives the sink protocol, a non-buffering
  device-like sink is handled without crashing, and the `HackRFSink` seam is
  confirmed guarded (`armed=False`, refuses to transmit).

## 2026-09-24 (earlier) — FM carrier-offset estimate & correct (patch 0017)

New core capability: `estimate_fm_cfo` / `correct_fm_cfo`, validated on the real
103.7 MHz capture's genuine crystal offset. Suite: 746 → 756 passed.

- **Method: the discriminator DC term.** Under a constant carrier offset Δf the
  differential discriminator picks up that same Δf at every sample, while the
  program audio averages to zero -- so the MEAN of the demodulated instantaneous
  frequency IS the offset. Channelized first (like `fm_pilot_excess_db`) so
  out-of-channel energy doesn't corrupt the mean; impulsive discriminator clicks
  are trimmed before averaging.
- **NOT the pilot.** With a differential discriminator a carrier offset adds a DC
  term but does NOT move the 19 kHz pilot (differentiation is invariant to a
  constant frequency shift), so the pilot carries no CFO information -- the trap
  the TODO's "or the pilot frequency" wording invited. A test pins this so nobody
  "improves" the estimator into it; the pilot's real role is a presence gate.
- **`correct_fm_cfo`** reuses `frequency_shift(-cfo)` and returns
  `(corrected_iq, cfo_hz)` so the applied correction is visible; estimation never
  mutates data (separate call), matching `estimate_cfo`'s contract.
- **Validated:** synthetic offsets (±500 Hz to ±12 kHz) recovered to <10 Hz with
  correct sign; the real capture carries −315 Hz (~3 ppm) corrected to −2 Hz,
  stable across the two halves (a real offset, not noise). 10 tests
  (`test_cfo.py`).

## 2026-09-23 (later) — Sub-8 Msps warning dedup; lint gate re-green (patches 0015–0016)

Two hygiene fixes after the CI landing. Suite: 744 → 746 passed.

- **The sub-8 Msps warning now dedupes for real (0016).** `dedup_warnings` used
  `redirect_stderr`, but hackrfpy emits the notice through
  `logging.getLogger("hackrfpy").warning()`; once anything installs a
  `StreamHandler` bound to the real stderr (a plain `logging.basicConfig` does
  it), `redirect_stderr` never sees the record and the same line printed once per
  probe (~16× per station in preflight). Fixed at the logging layer: a
  `logging.Filter` on the hackrfpy logger drops repeat WARNING+ records before
  any handler, bound or not; INFO progress chatter is left alone. Two regression
  tests cover the bound-handler path the old code missed.
- **Lint gate re-greened (0015).** Three ruff errors had slipped into two
  untracked diagnostic scripts that never passed the gate --
  `tools/diagnose_rate.py` (unused numpy import; a lambda assignment) and
  `tools/diagnose_path.py` (missing trailing newline). Fixed in-style (fix, not
  a blanket per-file-ignore, matching `preflight_collection`), so CI's ruff step
  is green again.

## 2026-09-23 — CI pipeline, typing gate, RNG determinism (+ the real flake)

Made the pipeline trustworthy: a CI workflow, a green mypy gate, deterministic
tests, and -- while wiring the lint gate -- the actual root cause of the
long-standing ~1-in-6 flake. Suite: 744 passed, ruff + mypy clean.

- **The flake, finally caught.** `tests/test_promote_sample_data.py` seeded its
  synthetic fixtures from `abs(hash(str(path)))`. Python's builtin string hash
  is per-process randomized (no PYTHONHASHSEED), and the path is a per-run
  pytest tmp dir, so the noise was reseeded every run. The "weak" fixture sat
  right at the health floor (amp=1.5 -> counts=4, the min), so an unlucky draw
  pushed it over and flipped its verdict. Two fixes: seed from the capture's
  DEFINING inputs via hashlib (process-independent, byte-identical fixtures),
  and drop the weak amp to 0.7 so it lands clearly BELOW the floor (counts~3)
  as a "genuinely bad capture" should. Verified deterministic across 20 runs
  with varied PYTHONHASHSEED. This is almost certainly the flake first seen
  2026-09-21; the earlier conftest numpy-seed helped but couldn't fix a
  hash()-level nondeterminism upstream of numpy.
- **CI workflow** (`.github/workflows/tests.yml`, copied from hackrfpy's shape):
  pytest across {windows, ubuntu, macos} x {3.11, 3.12, 3.13} with hardware
  tests deselected and coverage, plus a ruff + mypy lint job. `working-directory:
  sdr_dsp` (git root is one level up); `PYTHONHASHSEED: 0` set workflow-wide as
  a determinism guard.
- **mypy gate is green.** Fixed 5 real type errors (sigmf dict value type;
  widened `add_pa_nonlinearity` to accept the tuple its caller passes) and added
  a scipy `ignore_missing_imports` override (scipy ships no stubs). Not the
  py.typed-strict gate yet -- that + full annotations stay a tracked follow-up --
  but mypy's default checks now block regressions. `Success: no issues found in
  51 source files`.
- **ruff gate is green.** Autofixed 7 (incl. an F811 duplicate-import in
  core/__init__), wrapped the over-long export lines in the package __init__s,
  renamed a `l` loop var to `tap` in channelize, and added targeted
  per-file-ignores for intentional patterns (E402 in script preambles, E741 `l`
  in DSP index loops -- matching hackrfpy's own config, E702/E731 in teaching
  examples). Also removed ~10 pre-existing dead imports/vars across the test
  suite that the gate would otherwise have failed on.
- **RNG migration:** the 3 legacy global-`np.random` tests (test_util,
  test_sinks, test_io_and_sources) now use explicit `default_rng(seed)`, so
  determinism is local and visible rather than relying only on the conftest
  safety net.

## 2026-09-22 — FM stereo decoder (pilot-locked L/R)

New core capability: `fm_stereo_decode(composite, sample_rate)` recovers left
and right from a demodulated FM stereo multiplex. Suite: 734 → 744 passed.

- **`core/demod/analog.py`: `fm_stereo_decode`** + a small `_analytic_phase`
  helper (analytic signal via numpy FFT, no scipy -- house style). Algorithm:
  bandpass the 19 kHz pilot, double its analytic phase to synthesize a
  unit-amplitude 38 kHz reference phase-locked to the L-R subcarrier,
  coherently detect the subcarrier (2·<mpx·cos2wt>) for (L-R), lowpass the
  composite for (L+R), then matrix L=(sum+dif)/2, R=(sum-dif)/2. Scale matches
  fm_demod's (unnormalized); de-emphasis stays a separate opt-in stage.
- **Centered (zero-delay) filtering is load-bearing here.** First attempt used
  causal `fir_apply`; the pilot bandpass's ~312-sample group delay shifted the
  38 kHz reference relative to the composite, which scrambled and INVERTED the
  L-R recovery (L-only test showed R louder than L). `fir_apply_centered` on
  all three paths keeps pilot/sum/difference on one time base. Lesson worth
  keeping: coherent detection needs the reference and the signal aligned.
- **Validated to the dB on synthetic ground truth** (71-79 dB channel
  separation on distinct L/R tones; mono reconstructs L==R at input amplitude;
  L-only stays >15 dB out of R; stereo sum == mono, so mono-compatible) and on
  the **real 103.7 MHz capture** (genuine L-R content recovered, side/mono
  ~0.4 pre-de-emphasis -- a mono station would be ~0). *(Corrected later:
  with the 38 kHz reference phase used here the ratio on that capture is
  0.20; it became 0.45 with the phase fix of 2026-12-13.)*
- **`write_wav` extended to stereo**: accepts (N,2) with ONE shared
  normalization so the L/R balance isn't collapsed; mono path byte-identical
  (regression-tested). `fm_receiver.py --stereo` decodes and writes a 2-channel
  WAV, falling back to mono with a warning when no pilot is present.
- 10 new tests (6 stereo decode, 4 write_wav stereo).

## 2026-09-21 (later) — Real-data demod tests & the flaky-test fix

A critical pass on test realism, prompted by the observation that only 1 of 41
test files actually demodulates the real capture -- everything else is
synthetic self-consistency. Suite: 729 → 734 passed, and now deterministic.

- **`tests/test_real_demod_e2e.py` (5 tests)** runs the real `fm_receiver`
  chain on `sample_data/fm_2Msps.iq` (the ear-verified 103.7 MHz capture) and
  asserts on properties of genuine broadcast audio that synthesis can't vouch
  for: it demodulates to real program audio (not silence, no clipping, sane
  level), the spectrum has the broadcast low-frequency tilt (~12 dB, vs ~0 for
  noise -- with an explicit noise-contrast test so the tilt can't pass on
  hiss), the 19 kHz pilot stays >40 dB below program in the mono output, and
  the level is stable across the first vs second half of the capture.
  Tolerances are generous (measured with ~20 dB headroom) -- the point is
  "recovers real audio", not bit-exactness on a music broadcast.

- **Flaky-test fix (root cause + structural cure).** A rare (~1 in 6)
  full-suite failure that cleared on rerun. Three legacy tests (test_util,
  test_sinks, test_io_and_sources) draw from the global `np.random` without
  seeding; in isolation they pass, but in a full run the global state is
  whatever prior tests left it, so a tolerance-tight assertion could land on
  an unlucky draw -- an order-dependent flake. Fixed with an autouse conftest
  fixture that seeds `np.random` before every test, making runs reproducible
  regardless of order or selection. Verified: three consecutive full runs at
  734/734 where ~1-in-6 would previously fail. This cures the whole *class*;
  migrating the three tests to explicit `default_rng(seed)` generators is
  tracked in TODO as the local-intent follow-up.

## 2026-09-21 — N-level FSK smoothing & FM decimate-before-demod

Small, self-contained DSP/example patch (0011). Suite: 725 → 729 passed.

- **`fsk_demod_nlevel(smooth_samples=)`** added, matching `fsk_demod`'s
  2-level smoothing. N-level slicing packs decision bands close together, so
  per-sample discriminator noise scatters symbols across adjacent bands; a
  ~sps/2 moving average fixes it (4-FSK demo 33/40 → 40/40). Default 0 keeps
  the per-sample output byte-identical. `examples/fsk_decoder.py`'s 4-FSK
  branch now calls the library instead of hand-smoothing (the inline TODO
  from patch 0010 is closed); 2-FSK 40/40, 4-FSK 39/39 preserved. *(The demo
  sends 40 4-FSK symbols; the example's symbol count lost the last one. Fixed
  2026-12-16: 40/40.)*
- **`examples/fm_receiver.py` decimates the channel to 250 kHz before the
  discriminator**, mirroring the live path. 250 kHz divides every common
  HackRF rate (2/4/8/10/20 Msps) so capture→intermediate is pure decimation
  (2 Msps: ×8), then a small 24/125 resample to 48 kHz; odd rates fall back
  to a resample. Discriminator + de-emphasis now run on ~8× fewer samples;
  output audio spectrum unchanged (program in-band, pilot at −53 dB).
- **`.gitattributes` added** (LF policy) but normalization deliberately NOT
  run in this patch — a whole-tree `git add --renormalize` is its own commit
  so its whitespace diff never mixes with logic. Still pending.

Note: observed a rare (~1 in 6) flaky test failure during full-suite runs,
not from this patch (the new tests are seeded and hammer clean). Unidentified;
logged in TODO to catch with a seed sweep.

## 2026-09-20 — Capture validation, the dead-sample fix, and first real corpus

The shipped `sample_data/fm_2Msps.iq` was found to contain **no signal** — it
peaked at ~2 of 128 ADC counts (LO/DC only). Chasing that one bad file surfaced
a chain of related defects and produced the whole capture-validation layer.
Suite: 654 → 725 passed.

**Root causes found (not just the dead file):**
- **`capture_health` false positive.** The carrier check compared in-channel
  power against the *outer band edges* — exactly where the HackRF's baseband
  anti-alias filter rolls off — so receiver noise alone measured tens of dB of
  "excess" and passed. An empty capture at healthy gain looked fine. Fixed to
  reference a mid-band annulus, average in linear power, and use the loader's
  /128 full-scale.
- **Gain search optimized level, not signal.** All three collection tools
  walked the VGA (which amplifies signal and noise together) until the ADC
  level looked right, never touched the +14 dB RF amp, and never checked for a
  carrier — so on a weak antenna they amplified the noise floor into the target
  window and declared success. Replaced by `core.gain_search.search_gain`:
  front end (amp+LNA) chosen by a measured quality metric first, VGA for level
  second, and it refuses "ok" when the level converged on noise.
- **No "is this actually a station" check existed.** Added
  `fm_pilot_excess_db` — the 19 kHz stereo pilot standing above the demodulated
  noise floor. Amplified noise can fill the ADC and even hump the channel, but
  cannot manufacture a pilot. It **channelizes before discriminating**: at the
  full 8 Msps capture rate a real, by-ear-verified broadcast measured only
  +1.8 dB unfiltered vs +17–27 dB channelized (this bug would have *rejected*
  good captures — caught only because real data was on hand).
- **`capture_array` (hackrfpy) drops samples on Windows.** The stdout-pipe
  streaming path corrupts phase at 8 Msps while power stats stay healthy;
  every measurement probe was lying. Convicted by A/B against the file path on
  the same board/antenna/station minutes apart: pipe +7.2 dB channel / +1.4 dB
  pilot vs file +17.5 / +19.4 vs reference +20.6 / +26.5. All probes moved to a
  file-path helper (`sources/probe.py`); the corpus recordings always used the
  file path. Reported upstream. *(`tools/diagnose_rate.py` was missed and
  still used `capture_array` until 2026-12-16.)* *(Corrected 2026-12-23: the
  cause was not dropped samples. hackrf_transfer writes `-r -` through the
  Windows C runtime's text mode, so every 0x0A byte became 0x0D 0x0A and I/Q
  swapped from there on; how often depends on signal strength, not rate.
  Found and repaired in hackrfpy 1.3.0.)*

**New capability:**
- `capture_health` (fixed), `fm_pilot_excess_db`, `search_gain`, `peak_counts`,
  `sources/probe.py` (file-path probes + warning dedupe), public `get_window`.
- `tools/preflight_collection.py` — board → band sweep → station scoring by
  pilot → verified-quiet-frequency preflight, with `--simulate`. Sweeps below
  87.5 MHz for the quiet reference.
- `tools/import_reference_capture.py` — import a validated capture as sample
  data with before/after validation and full provenance in the sidecar;
  refuses anything without a pilot.
- `tools/make_synthetic_sample.py` — fully-specified synthetic FM fixture
  (`fm_synthetic_2Msps.iq`). *(Its pre-emphasis had a DC gain of 0.22, which
  put the pilot at ~30% of peak deviation instead of the stated ~9%. Fixed
  2026-12-16.)*
- `deemphasis` vectorized (bit-identical); 15 kHz audio lowpass added to the FM
  receivers so the 19 kHz pilot no longer leaks into the WAV (−36 → −85 dB).

**First real corpus:** `tools/collect_dev_data.py` collected a 17-capture FM set
at 106.5 MHz (reference lna=40/vga=2/amp on, pilot +23–30 dB): clean reference,
tuning offsets, 2→10 Msps rate ladder, gain ladder (buried→clipping), negative
controls. Two captures correctly flagged by validation (a below-band-quiet
occupancy at 87.7 MHz; a single-digit-count tolerance nit, since fixed).

**Shipped sample replaced:** `fm_2Msps.iq` is now a real ear-verified 103.7 MHz
capture (pilot +27.3 dB) with sha256-stamped provenance, not a placeholder.

**Also:** pyproject aligned to the hackrfpy layout (uv_build backend; dev group
now carries matplotlib/sounddevice/hackrfpy so `uv sync` stops uninstalling
them); examples cleaned (fsk_decoder uses the library `fsk_demod` for 2-FSK,
two_station_link uses `run_link`, dead imports dropped, private `_get_window`
replaced by public API). Regression tests pin every fix above.

Caveat: the pilot metric and gain strategy are validated against real FM
broadcast and a receive-chain model. The digital-modulation captures, absolute
power calibration, and the entire transmit/protocol path remain software-only
(§12).

## 2026-07-11 — Impairment modeling & feature extraction (fingerprint F0–F2/F4/F5)

New capability landed: the library can synthesize per-device analog-hardware
impairments and extract them back — the forward model as test oracle for the
estimators, same verify-against-truth discipline as the scipy filter tests. This
is the DSP layer only; turning feature vectors into a device *identity*
(classifier, labeled captures, trained model) is application logic that lives in
a separate consuming project, not here. The dividing line held: extractors are
general DSP, the classifier is not.

**Verified:** every estimator recovers its known impairment within tolerance
(imbalance gain < 0.05 dB, phase < 0.3° at the finite-sample floor); image ratio
rotation-invariant to 5 decimals; phase-noise step variance matches 2πΔν/fs to
3 figures. Separability guard (F5) reaches ~68% five-way on the two symbol-free
features alone (chance 20%). Suite: 355 → 379 passed, 1 skipped.

- **New `core/channel_impairments.py`** (forward model / oracle):
  `add_iq_imbalance` (α·s + β·s* conjugate-image), `add_pa_nonlinearity`
  (odd-order AM/AM+AM/PM polynomial), `add_phase_noise` (Wiener random-walk),
  and `DeviceImpairments`/`make_device_impairments`/`apply_device_impairments`
  (a frozen, seed-repeatable bundle = one virtual device). Sits beside
  `channel.py`, not inside it: that models propagation, this models the
  transmitter.
- **New `core/features/` package** (extractors): `impairments.py`
  (`iq_image_ratio` — the rotation-invariant, receiver-robust feature to
  classify on — plus split `estimate_iq_imbalance`, `estimate_cfo_ppm`,
  `estimate_phase_noise_variance`), `evm.py` (`decide_symbols`, `error_vector`,
  `evm_stats` — nine error-cloud moments), `fingerprint.py`
  (`fingerprint_vector` + stable `FEATURE_NAMES`, length 14; append-only).
- **Three physics guards baked into the code**, because the math constrains what
  is estimable and the library refuses to pretend otherwise: (1) properness —
  `estimate_iq_imbalance` warns when `|c|>0.5` (improper OOK/BPSK/DC reads
  modulation as device; clean OOK gives image ratio ~1.0); (2) constant-envelope
  PA blindness — `add_pa_nonlinearity` collapses to one complex constant on
  `|x|=A` signals (GFSK/FSK have no PA fingerprint, exact not approximate);
  (3) SNR trap — `evm_rms` is a distance-to-antenna thermometer, weight the
  shape moments. All three documented at the call site.
- **Flattened into `sdr_dsp.core`**: all synthesis + extraction functions import
  from the top level, house style.
- **New `tests/test_features.py` (24 tests)**: forward-model invariants,
  estimator round-trips against the oracle, rotation-invariance, the properness
  RuntimeWarning, and the F5 separability go/no-go.
- **`examples/impairment_extraction.py`**: synthesize known impairments, recover
  them, and the error-cloud demo (same 16-QAM + noise, four impairments — the
  geometry, not the size, is the signature). `--plot` shows the clouds. Scoped
  to the DSP boundary; no classification.
- **`sdr_dsp_REFERENCE.md` §13** (new; old §13–15 → §14–16) and an EXAMPLES.md
  section document the capability. API handbook regenerated to cover
  `core.features`.
- **License metadata fixed**: `pyproject.toml` declared MIT while both LICENSE
  files are GPL-2.0; toml now reads `license = "GPL-2.0-only"` (SPDX string),
  wheel metadata confirmed.

Caveat: F5 separability is proven only in simulation, against synthesized virtual
devices through `apply_channel`. Whether real same-model devices through a real
receiver satisfy S_B > S_W is an empirical measurement, not a theorem — the cheap
CFO-ppm capture experiment is the go/no-go before any classifier work. F3
(transient features) is scaffolded in the plan but deferred to the hardware era.

## 2026-07-10 — Pre-bench hardware-readiness fixes

Code review before first hardware TX found that the digital RX chain was
sim-calibrated: it assumed zero delay, zero carrier offset, and burst-aligned
blocks — the three things a real capture never gives you. All fixes are
opt-in; default outputs are byte-identical to before (pinned by test).

**Measured, full FSK packet chain:** delay sweep 12/20 → 20/20 (30 dB);
17 kHz CFO ~5/10 → 10/10 (20 dB); 8 kHz CFO at 8 dB SNR 0/30 → 30/30.

- **`pad_symbols=` on the digital modulators** (`ook/fsk/bpsk/qpsk_modulate`).
  Unpadded bursts put the first/last symbols at the buffer edges, where
  instantaneous-frequency edge effects + any delay corrupt them. Loopbacks at
  delay 0 hid this. Use ≥ 4 for anything leaving a same-buffer loopback.
- **`fsk_demod(threshold_hz="auto", smooth_samples=N)`.** "auto" thresholds at
  the amplitude²-weighted mean of the instantaneous frequency, self-centering
  under crystal CFO between two radios (±20 ppm ≈ ±17 kHz at 433 MHz).
  `smooth_samples` (~sps/2) is a cheap matched-filter stand-in. Docstring warns
  that `estimate_cfo` is the WRONG corrector for FSK (it finds the ±deviation
  tone, not the offset); `estimate_cfo`'s docstring says the same.
- **New timing primitive `sample_symbols(bits, sps, active=None)`.** Decimates
  a per-sample bit stream at the symbol-center phase estimated from transition
  positions (circular mean), with an optional envelope mask so silence flicker
  doesn't pollute the estimate. Delay-safe where the fixed stride
  `bits[sps//2::sps]` was not; glitch-tolerant where `slice_to_symbols` is not.
- **`LiveLink(carry_samples=N)`.** Frames split across two `on_rx_iq()` blocks
  were silently lost (streaming RX delivers arbitrary boundaries). Carries the
  previous block's tail forward; size ≥ one frame in samples. Overlap can
  re-find a frame — safe, ARQ sequence dedup exists for exactly this (tested
  end-to-end).
- **`find_bursts` auto-threshold floor: median → 1st percentile.** The median
  is only the noise floor when the record is mostly noise; on a
  burst-dominated capture it IS the signal level and one frame fragmented into
  ~5. Docstring now states the regimes and when to set `threshold` explicitly.
- **`remove_dc` caveat**: whole-record mean is biased on burst-dominated
  records — same trap. See `docs/DC_SPIKE.md` (new: DC spike origin, offset
  tuning recipe, per-device table).
- **Flattened the packet workflow API**: `build_frame`, `find_frames`, `crc16`,
  `apply_channel` (+ noise/cfo/delay), all modulators, pulse shaping, and
  `sample_symbols` now import from top-level `sdr_dsp`.
- **`LoopbackSink`**: internal chunk list, `.buffer` is a cached-concatenation
  property (was O(n²) growth per transmit).
- **`examples/two_station_link.py`** now uses the robust chain (padded TX;
  auto-threshold + smoothing + `sample_symbols` RX) — the template to copy for
  bench work.
- **New `tests/test_hardware_readiness.py` (44 tests)**, including the
  previously missing full-chain delay sweep — the closed-loop oracle had only
  ever run at delay 0, which is why 311 green tests coexisted with the delay
  bug. Suite: 355 passed.

Caveat: numbers are against `apply_channel` (AWGN + constant CFO + integer
delay). Fractional delay, drift, and real gain staging are what the wired
one-way bench test exists to prove.