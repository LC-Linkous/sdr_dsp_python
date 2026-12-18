# TODO

Open work, roughly in priority order, then known limitations. Delete an item
when it is done; `LOG.md` records what happened.

## Hardware validation

Only FM has been checked against real radio. Everything here needs a board on
the bench.

- [ ] Run `uv run pytest -m hardware tests/test_hardware_rx_smoke.py -v` with
      a HackRF connected. The test was written without a board, so its first
      run is its own validation. Set `SDR_DSP_TEST_FM_HZ` to a local station.
- [ ] Wired one-way TX bench test of the FSK packet chain
      (`examples/two_station_link.py`). The digital, TX and protocol paths
      are software-only until this runs.
- [ ] Two-SDR bench test (needs a second HackRF): one board runs
      `examples/transmit_examples.py`, the other captures, and the matching
      demodulator decodes it. This closes `demod(modulate(x)) == x` over a
      real channel instead of `apply_channel()`. Gate it behind the
      `hardware` marker.
- [ ] As digital captures (OOK/FSK/PSK) are collected, add end-to-end tests
      like `test_real_demod_e2e.py` that decode real recordings with known
      ground-truth bits.
- [ ] Listen to `fm_stereo_decode` on a live station, or on the shipped
      capture via `examples/fm_receiver.py --stereo` (writes a WAV). The
      38 kHz reference now uses the broadcast-standard phase, which took the
      shipped capture's side/mono ratio from 0.20 to 0.45; a listening check
      is the remaining confirmation.
- [ ] Re-verify `HackRFCapture.blocks()` live. hackrfpy 1.2.0 (now the
      minimum) fixes the dropped-byte I/Q swap in `PersistentReceiver.blocks()`
      and the stub test passes against it; a live capture has not been tried.
- [ ] Windows: `capture_array` / `open_receiver` corrupt the stream at
      8 Msps (LOG 2026-09-20). Seen with hackrfpy 1.1.0; recheck with 1.2.0
      by running `tools/hackrf_diagnostics.py` on the Windows machine: its
      capture-path check puts hackrf_transfer's own overrun count (`-B`) for
      a raw pipe next to hackrfpy's pipe paths on the same station. Overruns
      on the raw pipe = pipe throughput; a clean raw pipe but a bad
      hackrfpy row = hackrfpy. Until it is settled, measurement probes use
      `sources/probe.py` (file-backed). Also listen for glitches in
      `examples/live_fm_listen.py`.
- [ ] Recapture a native 2 Msps reference. `tools/hackrf_diagnostics.py`
      saves one (`iq/station_reference_2Msps.iq`, 2 s, with its sha256 and
      settings); promote it once its report is clean. The shipped sample is
      decimated from 8 Msps, which is fine but adds a processing step to its
      provenance.
- [ ] Find a verified quiet frequency at the test location and re-run
      `tools/collect_dev_data.py --only 5 --quiet <freq>`. 87.7 MHz and
      91.5 MHz both turned out to be occupied.
- [ ] CFO-ppm capture experiment: the cheap go/no-go for whether same-model
      devices separate on the fingerprint features (LOG 2026-07-11).

## Library

- [ ] RDS decoder at 57 kHz, building on the stereo decoder's pilot lock.
      First extend `tools/make_synthetic_sample.py` to encode real RDS groups
      (its 57 kHz carrier is random bits today), so there is synthetic ground
      truth; then validate against the 103.7 MHz capture, which carries real
      RDS.
- [ ] RTL-SDR adapter (`examples/rtlsdr_capture.py`): the first non-HackRF
      radio through the porting kit (`docs/ADDING_AN_SDR.md`,
      `examples/sdr_adapter_template.py`). RX-only, cu8. The adapter is
      testable offline; live verification and `rtlsdr_gain_model` on a real
      R820T tuner need a dongle.
- [ ] Rebuild `examples/live_fm_listen.py`'s `FMStream` on the `Streaming*`
      stages; the stereo path can then run live too.
- [ ] Impairment round-trip demo: `apply_device_impairments` -> carrier
      recovery -> `decide_symbols` -> `estimate_phase_noise_variance` against
      the reference. A naive version gives nonsense (the CFO rotates the
      constellation), so this needs design, not just wiring.
- [ ] Transient (turn-on) fingerprint features. Needs hardware captures.

## Tooling and docs

- [ ] Upload the raw 8 Msps captures as release assets under the tag
      `v0.3.0-captures` (what `tools/fetch_sample_data.py` downloads), then
      run `uv run python tools/fetch_sample_data.py --check`.
- [ ] Optional: a CI step that fetches those captures (cached by sha256), so
      the tests that need them run in CI. They skip today.
- [ ] Write up the capture-collection workflow where a user will find it
      (`HARDWARE.md` or a note under `notes/`): preflight -> `--calibrate`
      dry run -> collect, with a real `--calibrate` transcript, what the amp
      setting means in `search_gain`, and what the pilot metric and its
      ~6 dB threshold mean.

## Known limitations

- **Only FM is hardware-validated.** AM/SSB/CW, OOK/ASK, FSK, PSK and QAM
  are verified against synthesis only. `MODULATIONS.md` encodes this per
  scheme.
- **The gain search is validated against a model** and one real station, not
  across bands or antennas. It assumes SNR improves with amp and LNA gain and
  not with VGA gain, which is right for the HackRF in principle; do a
  `--calibrate` dry run before trusting a full collection.
- **`capture_array` is unsafe on Windows at high sample rates** (see above).
  New code that calls it directly reintroduces the corruption; use
  `sources/probe.py`.
- **An interrupted capture on Windows can orphan `hackrf_transfer.exe`**,
  which deadlocks the next capture. Recovery:
  `taskkill /IM hackrf_transfer.exe /F`.
- **Synthetic RDS is not real RDS.** Do not use the synthetic sample as RDS
  ground truth.
- **`symbol_sync` "locked" means the timing correction has settled, not that
  a signal is present.** A narrow loop settles on noise too. Pair it with an
  energy or SNR check.
- **`snr_db` assumes white noise** and is only as good as the band it is
  given: it measures the noise density outside `signal_band_hz` and assumes
  the same density under the signal.
- **`Pipeline.run(max_blocks=N)` does not flush** when it stops at the
  limit, even if the source happened to hold exactly N blocks. Call
  `flush()` when you know the stream has ended.
- **The API handbook is generated.** Regenerate it with
  `generate_api_handbook.py -o`; CI fails if it is stale. Do not edit it by
  hand.
- **Keep files LF.** CI checks the index. On Windows, make sure
  `git config core.autocrlf` is `false` or unset.
