# Contributing to sdr_dsp_python

Thanks for your interest. This is a project built for
experimental and educational purposes, and it's still pre-1.0 — the API can
change between minor versions.

## Issues and pull requests

**Issues are very welcome** — for bugs, reproductions, captures, documentation
problems, hardware reports, and feature ideas. Use the issue templates; each
one asks for what I actually need.

**Pull requests are welcome too.** To keep it simple:

1. **Small fixes** (a bug, a typo, a wrong doc, a missing test): just open
   the PR.
2. **Anything bigger** (a new feature, a new module, a changed API): open an
   issue first and say what you have in mind, so neither of us spends time
   on something that won't fit.
3. **Keep each PR to one change**, with a test for it when it is code. A bug
   fix is best accompanied by a test that fails without it.
4. **Run the checks** listed under "Running things yourself" below; CI runs
   the same ones.

That's it — no CLA and no sign-off. This is a single-maintainer project
worked on in spare time, so reviews may take a while, and the project is
still pre-1.0, so a PR may need a rebase if the code moved underneath it.

**Please fork freely**, too. The license permits it and you don't need my
permission.

Scope boundaries, so nobody spends time on something that isn't currently a match for
the main repo: no GUI, no flowgraph runtime, and no device dependencies in the core.

## What is genuinely useful

**Bug reports.** These are the most valuable thing you can send, and testing
against a capture I've never seen is exactly the kind of coverage I can't
generate alone. Use the bug template (please).

**Reproductions.** If something misbehaves on your own recording, a short
script plus a description of the capture (sample rate, datatype, center
frequency) is worth far more than a patch. If the recording is small and you're
able to share it, better still.

**Diagnostic bundles.** A few scripts measure a setup and write a report you
can attach to an issue. Run them from `sdr_dsp/`:

- `examples/inspect_capture.py your_capture.iq` checks a recording: its
  format, sample rate, power, DC offset, and whether the ADC clipped. No
  radio needed; see "Before you file a bug" below.
- `tools/hackrf_diagnostics.py` measures a HackRF One end to end: gain,
  sample rates, dropped samples, frequency error and the noise floor. It
  writes a `diagnostics_<timestamp>.zip`; attach that.
  `--no-iq-in-bundle` keeps it under 1 MB, and `--simulate` runs it without
  a radio, to see what it does first. With a radio it needs hackrfpy (the
  `examples-hackrf` extra: `uv sync --extra examples-hackrf`) and hackrf-tools.
- `tools/bench_session.py --station <frequency>` runs the longer bench
  measurements (live streaming, gain behaviour) and prints the zip to send.

All of them only receive: none transmits or touches firmware.

**Documentation problems.** Wrong, stale, or confusing docs — including
anything in an example's docstring — are bugs. Report them the same way; quote
the passage and say what it should have said.

**Hardware reports.** If you ran something on a board (yours, or a radio this
library has never been tested with), use the hardware/bench report template, whether it
worked or not. See [`docs/ADDING_AN_SDR.md`](docs/ADDING_AN_SDR.md) for how
a port is done and recorded.

**Feature ideas.** Use the feature template. Say what you'd use it for; a
concrete signal or workflow is far more persuasive than a general capability.

## Before you file a bug

Run the capture check first:

```bash
cd sdr_dsp
uv run python examples/inspect_capture.py your_capture.iq
```

Most "it ran without errors but the output is silent or looks like noise"
reports are a property of the recording rather than the DSP. Typically this is
an antenna that wasn't connected, gain too low, or a capture tuned to a dead frequency. 
An 8-bit capture using only a couple of ADC counts of range has nothing in it, and
no amount of processing will find a signal that was never recorded. The check
will tell you.

Then try to reproduce against `sample_data/`. If it reproduces there, I can fix
it without your hardware, which helps fixes move quickly.

## Capture data: two tiers

Recordings live in one of two places, and the distinction matters:

- **`sample_data/`** is committed. Every clone carries it, the examples
  default to it, and the test suite runs against it. Small and curated.
- **`dev_data/`** is gitignored. It is the full working corpus produced by
  `tools/collect_dev_data.py` — the same station recorded at several sample
  rates, several gains, tuned on and off center, plus deliberate
  known-negatives. Tens of megabytes, useful to have on the machine doing
  the development, not something to carry in git forever.

Captures move from the second to the first through
`tools/promote_to_sample_data.py` (or, for a validated reference recording,
`tools/import_reference_capture.py`), never by hand. Both re-run
`capture_health` on the file *after* copying it and refuse a capture that
fails its own declared expectation; the promote script records the source,
gain settings, and both health results in `sample_data/manifest.json`, the
import script writes the provenance into the SigMF sidecar. A hand-copied
file loses exactly the record that would catch a bad recording, which is how
a noise-floor capture once came to ship as the FM example's default input.
See [`sdr_dsp/sample_data/README.md`](sdr_dsp/sample_data/README.md) for
what is there now.

## Running things yourself

This project uses [uv](https://docs.astral.sh/uv/). The installable project
lives in the `sdr_dsp/` subdirectory — the one with `pyproject.toml`, one level
below the repo root.

```bash
cd sdr_dsp
uv sync                       # numpy + scipy + dev tools, editable install
uv run pytest -q              # the suite (hardware tests deselected by default)
uv run python examples/fm_receiver.py sample_data/fm_2Msps.iq --out out.wav
```

Run everything through `uv run` so the synced environment is used. A bare
`python ...` can silently pick up a different environment.

The examples import `sdr_dsp` as an installed package — there are no
`sys.path` shims — so `uv sync` has to have run first. Once it has, examples
work from any directory.

Optional extras (`plotting`, `audio`, `examples-hackrf`, `examples`) are only
needed by some examples; the library core needs none of them. They are listed
in [`sdr_dsp/README.md`](sdr_dsp/README.md).

Tests that need a connected HackRF are marked `@pytest.mark.hardware`, are
deselected from a bare `pytest`, and skip themselves when run explicitly
(`pytest -m hardware`) with no device present.

Before opening a pull request, run the gates CI applies: `uv run pytest`,
`uv run ruff check . ../docs/dev_handbook`, `uv run mypy`, `uv lock --check`,
LF line endings in the index, and the API handbook regenerated
(`uv run python ../docs/dev_handbook/generate_api_handbook.py --check
../docs/dev_handbook/sdr_dsp_API_HANDBOOK.md`). The workflow file is
`.github/workflows/tests.yml`.

## How the code is organized

Two rules explain most of the structure:

**The radio DSP is the library's own code.** Filtering, demodulation,
modulation, resampling, mixing, and measurement are implemented here. `scipy`
is a design-time tool, not a runtime crutch: `scipy.signal` *designs* filter
coefficients, `numpy.fft` provides the FFT, and scipy doubles as a test oracle
that the library's own implementations are verified against. The exception is
recursive (IIR) filtering, which runs through scipy at runtime because a
per-sample feedback loop can't be vectorized in numpy: `iir_apply` and
`StreamingIIR` use `sosfilt`, and FM de-emphasis and the squelch's power
smoothing use `lfilter`. If you're reporting a numerical discrepancy, that
oracle relationship is usually where to look.

**The core is device-agnostic.** Core DSP operates on `complex64` arrays and
knows nothing about any radio. IQ arrives through a *source* satisfying the
`IQSource` protocol and leaves through a *sink*. Device adapters live in user
code — `examples/hackrf_capture.py` and `examples/hackrf_sink.py` are
references for each side.

Everything in the core is verified either against scipy as an oracle or against
a synthetic signal with known ground truth. `tests/helpers/signals.py` holds the
generators.

## Code of conduct

Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

This project is licensed under the **GNU GPL, version 2 or (at your option)
any later version** (`GPL-2.0-or-later`). By opening a pull request, or
sharing code, snippets or captures in an issue, you agree that your
contribution is offered under those same terms, and that it is yours to
offer (you wrote it, or have the right to submit it).