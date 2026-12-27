# sdr_dsp — Definitive API Handbook

> **Auto-generated** from the source by `docs/dev_handbook/generate_api_handbook.py`. Every signature, parameter, default, and docstring is extracted directly from the code, so this handbook cannot drift from the library. Re-run the generator after any API change.

> For architecture, philosophy, extension guides, hardware notes, and diagrams, see `sdr_dsp_REFERENCE.md`. This document is the exhaustive call-level reference.

> **Reading the tables:** where the *Type* column is blank, the library documents argument types in the docstring rather than via annotations — read the function's docstring for the expected dtype and shape (typically `numpy.complex64` IQ arrays, `float` rates in Hz, and `bytes`/bit-arrays for the protocol layer). A *Default* of `*required*` means the argument is positional and mandatory.

> **Note on ARQ:** `window_size=1` is stop-and-wait (the default); `window_size=N` is sliding-window Selective Repeat. The opt-in `ARQ(cumulative_ack=True)` acknowledges the contiguous high-water mark instead of each frame. Both ACK modes are validated correct under heavy random and burst loss — see `sdr_dsp_REFERENCE.md` §11.1.

## Modules

- [Top-level package](#top-level-package)
- [core — pure DSP](#core--pure-dsp)
- [core.demod — demodulators](#core.demod--demodulators)
- [core.modulate — modulators](#core.modulate--modulators)
- [core.features — fingerprint extractors](#core.features--fingerprint-extractors)
- [sources — receive seam](#sources--receive-seam)
- [sinks — output & transmit seam](#sinks--output-&-transmit-seam)
- [io — file formats](#io--file-formats)
- [stream — orchestration](#stream--orchestration)
- [link — ARQ protocol](#link--arq-protocol)

---

## Top-level package

Lazily-loaded submodules and the flattened DSP API.

Import: `import sdr_dsp`

### Classes

### class `AGC`

Streaming AGC: the agc() loop with memory across blocks.

A per-block AGC that reset each block would lurch at every boundary. This
holds the gain and level between blocks so the loop is continuous, and calls
the same agc() core -- it adds memory, not new DSP. Use it as a Pipeline
stage; the last gain trace is kept on `.last_gain` so a .tap() can watch it.

    stage = AGC(mode="rms", target=1.0, attack=0.01, decay=0.001)
    pipe.add(stage, "agc").tap(lambda b: meter.update(stage.last_gain))

Like the function, it never hides what it did: every processed block has its
gain trace available, and the same caveats apply (do calibration before AGC;
set max_gain to bound silent-gap runaway).


**Constructor:** `AGC(self, mode: 'str' = 'rms', target: 'float' = 1.0, attack: 'float' = 0.01, decay: 'float' = 0.001, max_gain: 'float | None' = None) -> None`

| Parameter | Type | Default |
|---|---|---|
| `mode` | `str` | `'rms'` |
| `target` | `float` | `1.0` |
| `attack` | `float` | `0.01` |
| `decay` | `float` | `0.001` |
| `max_gain` | `float | None` | `None` |


**Methods:**

#### `reset(self) -> 'None'`

Forget the carried state (start the next block fresh).



**Attributes:**

- `mode`: `str`
- `target`: `float`
- `attack`: `float`
- `decay`: `float`
- `max_gain`: `float | None`



### class `ArraySource`

The simplest source: wrap an in-memory complex64 array.

Useful for tests, synthetic signals, and feeding already-loaded data into
the same pipeline code a file or device would drive.


**Constructor:** `ArraySource(self, iq: 'np.ndarray', sample_rate: 'float', center_freq: 'float' = 0.0, block_size: 'int' = 65536) -> 'None'`

| Parameter | Type | Default |
|---|---|---|
| `iq` | `np.ndarray` | *required* |
| `sample_rate` | `float` | *required* |
| `center_freq` | `float` | `0.0` |
| `block_size` | `int` | `65536` |


**Methods:**

#### `blocks(self) -> 'Iterator[np.ndarray]'`

Yield the array in consecutive ``block_size`` slices (last may be short).


#### `read(self, n_samples: 'int') -> 'np.ndarray'`

Return the first n_samples of the array (all of it if it is shorter).

| Parameter | Type | Default |
|---|---|---|
| `n_samples` | `int` | *required* |




### class `BERResult`

ber: errors / bits. errors, bits: the counts. shift: received-stream
offset that gave the best alignment (rx[shift + i] compared with tx[i]).
inverted: True when the best match was the complement (a 180-degree
phase ambiguity); errors then counts against the complement.


**Attributes:**

- `ber`: `ForwardRef('float')`
- `errors`: `ForwardRef('int')`
- `bits`: `ForwardRef('int')`
- `shift`: `ForwardRef('int')`
- `inverted`: `ForwardRef('bool')`



### class `Calibration`

A dBFS->dBm offset plus the conditions it was measured under.

The offset alone is a footgun -- it's only valid for the receive-chain setup
it was measured at. So a Calibration carries that context: `frequency_hz`
(first-class, for the drift warning) and a free-form `conditions` dict for
everything else (gains, antenna, SDR model, temperature -- whatever you want
to record). `notes` and `measured_at` are for your own bookkeeping.

Apply it with `.power_dbm(iq)`. If you apply it far from `frequency_hz`, it
warns (the offset drifts with frequency); pass `warn=False` to silence, or
widen/disable the threshold with `drift_warn_hz`.


**Constructor:** `Calibration(self, offset_db: 'float', frequency_hz: 'float | None' = None, conditions: 'dict[str, Any]' = <factory>, notes: 'str' = '', measured_at: 'str' = '', drift_warn_hz: 'float' = 5000000.0) -> None`

| Parameter | Type | Default |
|---|---|---|
| `offset_db` | `float` | *required* |
| `frequency_hz` | `float | None` | `None` |
| `conditions` | `dict[str, Any]` | `<factory>` |
| `notes` | `str` | `''` |
| `measured_at` | `str` | `''` |
| `drift_warn_hz` | `float` | `5000000.0` |


**Methods:**

#### `load(path: 'str | os.PathLike[str]') -> 'Calibration'`

Load a calibration saved by `save`.

| Parameter | Type | Default |
|---|---|---|
| `path` | `str | os.PathLike[str]` | *required* |


#### `power_dbm(self, iq: 'Any', at_frequency_hz: 'float | None' = None, warn: 'bool' = True) -> 'float'`

Absolute power of `iq` in dBm, using this calibration's offset.

at_frequency_hz: the frequency `iq` was captured at, if known. When both
    this and the calibration's frequency_hz are set, applying the
    calibration more than drift_warn_hz away raises a warning (the offset
    is only valid near where it was measured).
warn: set False to silence the drift warning for this call.

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `at_frequency_hz` | `float | None` | `None` |
| `warn` | `bool` | `True` |


#### `save(self, path: 'str | os.PathLike[str]') -> 'str'`

Write the calibration to a human-readable JSON file.

| Parameter | Type | Default |
|---|---|---|
| `path` | `str | os.PathLike[str]` | *required* |



**Attributes:**

- `offset_db`: `float`
- `frequency_hz`: `float | None`
- `conditions`: `dict[str, Any]`
- `notes`: `str`
- `measured_at`: `str`
- `drift_warn_hz`: `float`



### class `DemodResult`

Hard bits plus the soft information behind them.

bits: uint8 array of 0/1, k bits per symbol for a 2^k-ary scheme.
soft: per-symbol decision information; its meaning depends on the demod
      (bpsk/dbpsk: the real-axis statistic, float64; qpsk/qam16: the
      chosen constellation points, complex64; psk8: the sector index,
      uint8; dqpsk: the differential angle, float64). Confidence,
      constellation plots and EVM all start from here.


**Attributes:**

- `bits`: `ForwardRef('np.ndarray')`
- `soft`: `ForwardRef('np.ndarray')`



### class `EqualizerResult`

output: equalized symbols (complex64), one per input symbol, aligned
with the input (the centre tap is the reference). taps: the final
weights. error: |error| per symbol (float64): it falls as the equalizer
converges; its tail is the residual (noise + unremoved ISI).


**Attributes:**

- `output`: `ForwardRef('np.ndarray')`
- `taps`: `ForwardRef('np.ndarray')`
- `error`: `ForwardRef('np.ndarray')`



### class `FECResult`

bits: decoded data bits. corrected: number of bit errors the decoder
corrected (Hamming) or the number of received code bits that disagree
with the re-encoded decision (Viterbi): a channel-error estimate.


**Attributes:**

- `bits`: `ForwardRef('np.ndarray')`
- `corrected`: `ForwardRef('int')`



### class `FileSource`

An IQSource backed by a SigMF recording on disk.

sample_rate and center_freq come from the sidecar (read cheaply, without
loading the samples). blocks() streams the file in block_size chunks read
incrementally from disk; .iq loads the whole recording lazily if you ask.

Args:
    path:           the .iq / .sigmf-data / .sigmf-meta path.
    block_size:     samples per block from blocks().
    count:          limit reading to this many samples (None = whole file).
    offset_samples: skip this many samples from the start.


**Constructor:** `FileSource(self, path: 'str | os.PathLike[str]', block_size: 'int' = 65536, count: 'int | None' = None, offset_samples: 'int' = 0) -> 'None'`

| Parameter | Type | Default |
|---|---|---|
| `path` | `str | os.PathLike[str]` | *required* |
| `block_size` | `int` | `65536` |
| `count` | `int | None` | `None` |
| `offset_samples` | `int` | `0` |


**Methods:**

#### `blocks(self) -> 'Iterator[np.ndarray]'`

Yield the recording in block_size chunks, read from disk on demand.

Each block is read with its own seek+read, so memory use stays at one
block regardless of file size. If .iq has already been loaded (small-file
path), slice that instead of re-reading.


#### `read(self, n_samples: 'int') -> 'np.ndarray'`

Read up to n_samples from the start of THIS source's range (offset
and count respected, like blocks()). Streams from disk without loading
the whole file.

| Parameter | Type | Default |
|---|---|---|
| `n_samples` | `int` | *required* |




### class `FrequencyResponse`

A filter's response on a frequency grid.

freqs_hz:            the grid (0..sample_rate/2 for real taps; the full
                     -fs/2..fs/2 for complex taps).
magnitude_db:        20*log10|H|.
phase_rad:           unwrapped phase.
group_delay_samples: -d(phase)/d(omega), in samples (a linear-phase FIR
                     reads (len(taps)-1)/2 everywhere).


**Attributes:**

- `freqs_hz`: `ForwardRef('np.ndarray')`
- `magnitude_db`: `ForwardRef('np.ndarray')`
- `phase_rad`: `ForwardRef('np.ndarray')`
- `group_delay_samples`: `ForwardRef('np.ndarray')`



### class `IQSource`

Anything that can provide IQ samples plus the metadata to interpret them.

Attributes:
    sample_rate: samples per second (Hz).
    center_freq: RF center frequency the samples were captured at (Hz).

Implementations provide ``blocks()`` to stream decoded complex64 arrays.
A bounded source may also support ``read(n)``; unbounded/live sources need
only ``blocks()``.


**Constructor:** `IQSource(self, *args, **kwargs)`

| Parameter | Type | Default |
|---|---|---|
| `args` (*args) |  | *required* |
| `kwargs` (**kwargs) |  | *required* |


**Methods:**

#### `blocks(self) -> 'Iterator[np.ndarray]'`

Yield complex64 blocks until the source is exhausted or stopped.



**Attributes:**

- `sample_rate`: `float`
- `center_freq`: `float`



### class `LoopDiagnostics`

Per-sample evidence of a recovery loop's behavior.

error:    the loop's error signal each sample (phase error, or timing
          error). Its settling toward ~0 is convergence.
estimate: the running quantity the loop tracks (accumulated phase, or the
          fractional sample offset).
lock:     per-sample boolean trace -- True where the error variance over a
          sliding window is below the lock threshold.
locked:   summary -- True if the loop was locked over the final portion.
          This means the correction SETTLED, not that a signal is there:
          a narrow loop settles on noise too, so pair it with an energy
          or SNR check before trusting the output.


**Constructor:** `LoopDiagnostics(self, error: 'np.ndarray', estimate: 'np.ndarray', lock: 'np.ndarray', locked: 'bool' = False) -> None`

| Parameter | Type | Default |
|---|---|---|
| `error` | `np.ndarray` | *required* |
| `estimate` | `np.ndarray` | *required* |
| `lock` | `np.ndarray` | *required* |
| `locked` | `bool` | `False` |


**Methods:**

#### `to_csv(self, path: 'str | os.PathLike[str]') -> 'str'`

Write the per-sample diagnostics to a CSV (sample, error, estimate,
lock). Useful for plotting convergence outside the library.

| Parameter | Type | Default |
|---|---|---|
| `path` | `str | os.PathLike[str]` | *required* |



**Attributes:**

- `error`: `np.ndarray`
- `estimate`: `np.ndarray`
- `lock`: `np.ndarray`
- `locked`: `bool`



### class `ManchesterResult`

bits: the decoded bits. invalid: per-bit mask, True where the chip
pair had no transition (00 or 11): a chip error or lost alignment; the
bit there is a guess. offset: the chip offset (0 or 1) decoded from.


**Attributes:**

- `bits`: `ForwardRef('np.ndarray')`
- `invalid`: `ForwardRef('np.ndarray')`
- `offset`: `ForwardRef('int')`



### class `PLLResult`

output: the input de-rotated by the loop's phase (a locked tone sits
at 0 Hz, phase 0; complex64). phase_rad: the NCO phase per sample.
freq_hz: the NCO frequency per sample (the tracked tone's frequency
once locked). error: the phase detector output (radians).


**Attributes:**

- `output`: `ForwardRef('np.ndarray')`
- `phase_rad`: `ForwardRef('np.ndarray')`
- `freq_hz`: `ForwardRef('np.ndarray')`
- `error`: `ForwardRef('np.ndarray')`



### class `Pipeline`

A source + an ordered chain of block->block stages (and taps).

Build declaratively and run:

    pipe = (Pipeline(source)
            .add(StreamingFIR(taps), "filter")
            .add(StreamingFMDemod(fs, 75000), "demod")
            .tap(lambda b: meter.update(b)))      # live peek, flow unchanged
    audio = pipe.run()                            # or run(sink=write_audio)

Stages transform the block; taps observe it and return nothing (the original
block continues). Order matters and is preserved.

Use the ``Streaming*`` stages (``sdr_dsp.stream.stages``) for anything with
memory -- filters, mixers, the FM discriminator, resamplers. A bare core
function such as ``lambda b: fir_apply(b, taps)`` restarts its delay line
at every block and clicks at every seam; it is fine only for stages that
are genuinely per-sample (``to_db``, ``am_demod`` without dc_block, a
slicer) or for taps.


**Constructor:** `Pipeline(self, source: 'IQSource') -> 'None'`

| Parameter | Type | Default |
|---|---|---|
| `source` | `IQSource` | *required* |


**Methods:**

#### `add(self, fn: 'Callable[[np.ndarray], np.ndarray]', name: 'str | None' = None) -> 'Self'`

Append a transforming stage (block -> block).

| Parameter | Type | Default |
|---|---|---|
| `fn` | `Callable[[np.ndarray], np.ndarray]` | *required* |
| `name` | `str | None` | `None` |


#### `describe(self) -> 'str'`

Return the chain as inspectable text (the pipeline is data).


#### `flush(self) -> 'list[np.ndarray]'`

Drain the look-ahead held inside stages once the stream has ended.

Stages with internal look-ahead (``StreamingResampler``) hold back the
last few output samples until they know the stream is over; without a
flush that tail is silently lost. This walks the chain in order: each
stage that exposes ``flush()`` is asked for its tail, and that tail is
threaded through every LATER stage (taps included) exactly like a
normal block -- so a downstream stage with its own look-ahead receives
the upstream tail before being flushed itself.

Returns the list of non-empty processed tail blocks (usually 0 or 1).
``run()`` and ``stream()`` call this when the source is exhausted;
call it yourself only if you drive ``process_block`` by hand.
Flushing twice is harmless: a drained stage returns nothing.


#### `process_block(self, block: 'np.ndarray') -> 'np.ndarray'`

Thread a single block through every stage. Useful for testing and
for driving the pipeline from an external loop (e.g. a GUI timer).

| Parameter | Type | Default |
|---|---|---|
| `block` | `np.ndarray` | *required* |


#### `run(self, sink: 'Callable[[np.ndarray], Any] | None' = None, profile: 'bool' = False, max_blocks: 'int | None' = None) -> 'list[np.ndarray] | None | tuple[list[np.ndarray] | None, PipelineStats]'`

Pull blocks from the source, process each, deliver to sink.

sink:       callable(result_block) -> None. If None, results are
            collected and returned as a list.
profile:    if True, also return PipelineStats (per-stage timing).
max_blocks: stop after this many blocks (useful for live sources).

When the source runs dry the stages are flushed (see ``flush``) and
any tail is delivered like a final block, so a Pipeline run produces
the same sample count as the whole-record function. Stopping early via
``max_blocks`` does NOT flush: the stream was cut, not ended.

Exactly ``max_blocks`` blocks are pulled from the source -- the limit
is checked before asking for the next block, so nothing is taken from
a live source and thrown away, and a second ``run`` carries on with
the very next block. It follows that a finite source holding exactly
``max_blocks`` blocks counts as cut (the run cannot know it was the
end without pulling one more) and is not flushed; call ``flush()``
yourself if you know the stream is over.

Returns the result list (or None if a sink was given); if profile,
returns (results_or_None, PipelineStats).

| Parameter | Type | Default |
|---|---|---|
| `sink` | `Callable[[np.ndarray], Any] | None` | `None` |
| `profile` | `bool` | `False` |
| `max_blocks` | `int | None` | `None` |


#### `stream(self, max_blocks: 'int | None' = None) -> 'Iterator[np.ndarray]'`

Run as a generator, yielding each processed block lazily.

This is the bridge to the generator-chain style: a Pipeline can be
consumed lazily, so it composes with other generators and stays
memory-friendly for long/continuous streams. Like ``run``, it flushes
the stages' look-ahead when the source is exhausted (not when cut by
``max_blocks``) and yields any tail as a final block.

| Parameter | Type | Default |
|---|---|---|
| `max_blocks` | `int | None` | `None` |


#### `tap(self, fn: 'Callable[[np.ndarray], Any]', name: 'str | None' = None) -> 'Self'`

Append an observing stage (block -> ignored). Flow is unchanged.

A tap is how live display attaches: fn receives the current block and
does whatever it likes (update a plot, accumulate a message) without
affecting what the next stage sees.

| Parameter | Type | Default |
|---|---|---|
| `fn` | `Callable[[np.ndarray], Any]` | *required* |
| `name` | `str | None` | `None` |




### class `SquelchResult`

output: the input with closed stretches set to zero (same dtype policy
as the input: complex64 for IQ, float64 for real). open: boolean mask,
True where the squelch was open. power_dbfs: the smoothed power the
decision was made on (float64, per sample).


**Attributes:**

- `output`: `ForwardRef('np.ndarray')`
- `open`: `ForwardRef('np.ndarray')`
- `power_dbfs`: `ForwardRef('np.ndarray')`



### Functions

### `add_cfo(iq: 'Any', sample_rate: 'float', cfo_hz: 'float') -> 'np.ndarray'`

Apply a carrier frequency offset (Hz). OUR code.

Multiplies by a complex exponential at cfo_hz -- the rotation a real link
imposes when the TX and RX oscillators differ. Recoverable on the RX side by
carrier recovery, or measurable with estimate_cfo.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `cfo_hz` | `float` | *required* |


**Returns:** `np.ndarray`



### `add_delay(iq: 'Any', delay_samples: 'int') -> 'np.ndarray'`

Delay the signal by an integer number of samples (zero-pad the front).

Models propagation delay / a late frame start. The output is the same length
as the input (the tail is truncated); negative delay advances. OUR code.

delay_samples must be a whole number: a fractional delay needs an
interpolating filter, which this does not do, and is refused rather than
truncated.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `delay_samples` | `int` | *required* |


**Returns:** `np.ndarray`



### `add_noise(iq: 'Any', snr_db: 'float', seed: 'int | None' = None, rng: 'np.random.Generator | None' = None) -> 'np.ndarray'`

Add complex AWGN at a specified SNR (dB) relative to the signal. OUR code.

Measures the signal's mean power, computes the noise power for the requested
SNR, and adds complex Gaussian noise at that level. This is the honest way to
set noise -- by the SNR you want, not an arbitrary amplitude.

seed: int for a reproducible draw, as apply_channel / add_phase_noise take
      it. rng: an existing np.random.Generator to draw from instead (one
      of the two; rng wins if both are given). Neither -> fresh entropy.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `snr_db` | `float` | *required* |
| `seed` | `int | None` | `None` |
| `rng` | `np.random.Generator | None` | `None` |


**Returns:** `np.ndarray`



### `agc(iq: 'Any', mode: 'str' = 'rms', target: 'float' = 1.0, attack: 'float' = 0.01, decay: 'float' = 0.001, max_gain: 'float | None' = None, _initial_gain: 'float' = 1.0, _initial_level: 'float | None' = None) -> 'tuple[np.ndarray, np.ndarray]'`

Apply automatic gain control. Returns (adjusted_iq, gain_trace). OUR code.

Drives the signal level toward `target` with a one-pole tracking loop. The
gain rises slowly when the signal is weak (decay rate) and clamps down
quickly when it's strong (attack rate) -- fast attack avoids clipping, slow
decay avoids pumping on noise. Both rates are in (0, 1]; larger = faster.

mode:     "rms" tracks average power (smoother; good for analog/voice),
          "peak" tracks the running peak (twitchier; better anti-clipping).
target:   the level the loop steers the signal toward (> 0): the rms
          amplitude in "rms" mode, the peak amplitude in "peak" mode.
attack:   tracking rate when the measured level is ABOVE target (gain down).
decay:    tracking rate when the measured level is BELOW target (gain up).
max_gain: optional ceiling on the gain (None = no ceiling; see the module
          note about gain runaway during silence).

Returns:
    adjusted_iq:  iq * gain_trace
    gain_trace:   the per-sample gain that was applied (same length as iq).
                  This is the whole point -- it makes the AGC observable and
                  reversible: iq == adjusted_iq / gain_trace.

The _initial_* args let the streaming AGC stage continue a loop across blocks
and aren't normally set by hand.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `mode` | `str` | `'rms'` |
| `target` | `float` | `1.0` |
| `attack` | `float` | `0.01` |
| `decay` | `float` | `0.001` |
| `max_gain` | `float | None` | `None` |
| `_initial_gain` | `float` | `1.0` |
| `_initial_level` | `float | None` | `None` |


**Returns:** `tuple[np.ndarray, np.ndarray]`



### `am_demod(iq: 'Any', dc_block: 'bool' = True) -> 'np.ndarray'`

Demodulate amplitude modulation: the envelope (magnitude). OUR code.

Returns the real envelope |iq|. With dc_block, the mean (carrier DC) is
removed so the output swings around zero like audio.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `dc_block` | `bool` | `True` |


**Returns:** `np.ndarray`



### `am_modulate(message: 'Any', modulation_index: 'float' = 0.5) -> 'np.ndarray'`

AM-modulate a real message into IQ. Inverse of am_demod. OUR code.

Amplitude modulation rides the message on the carrier envelope:
(1 + k*m) carrier. am_demod recovers it with an envelope detector. Keep
modulation_index <= 1 to avoid over-modulation (envelope going negative,
which the envelope detector can't undo).

message:          real message, roughly [-1, 1].
modulation_index: depth k of modulation (0..1). >1 over-modulates.

Returns complex64 IQ with the message in its magnitude.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `message` | `Any` | *required* |
| `modulation_index` | `float` | `0.5` |


**Returns:** `np.ndarray`



### `apply_channel(iq: 'Any', sample_rate: 'float | None' = None, snr_db: 'float | None' = None, cfo_hz: 'float | None' = None, delay_samples: 'int' = 0, scale: 'float' = 1.0, phase: 'float' = 0.0, seed: 'int | None' = None) -> 'np.ndarray'`

Pass a signal through a simulated channel. OUR code.

Applies, in order: delay -> scale/phase -> CFO -> noise. Every impairment is
explicit and optional; with no impairments set, returns the signal unchanged
(a no-op channel). Units are the ones you reason in:

    snr_db:        target SNR in dB (None = noiseless). Needs nothing else.
    cfo_hz:        carrier frequency offset in Hz (requires sample_rate).
    delay_samples: integer sample delay (propagation / late start).
    scale:         amplitude multiplier (path loss / gain).
    phase:         constant phase rotation in radians.
    seed:          seed the noise RNG for reproducible channels.

Returns the degraded complex64 signal, same length as the input. Pair it with
the chain: modulate -> build_frame -> apply_channel -> demod -> find_frames,
to test how the link holds up before any hardware.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float | None` | `None` |
| `snr_db` | `float | None` | `None` |
| `cfo_hz` | `float | None` | `None` |
| `delay_samples` | `int` | `0` |
| `scale` | `float` | `1.0` |
| `phase` | `float` | `0.0` |
| `seed` | `int | None` | `None` |


**Returns:** `np.ndarray`



### `ber_theory(modulation: 'str', ebn0_db: 'Any') -> 'np.ndarray'`

Theoretical AWGN bit error rate at ``ebn0_db`` (scalar or array).

modulation: "bpsk", "qpsk" (Gray), "8psk" (Gray, nearest-neighbour
approximation, tight above ~4 dB), "16qam" (Gray, same approximation),
"dbpsk", "dqpsk" (Gray, exact), "fsk_coherent", "fsk_noncoherent"
(orthogonal binary FSK), "ook_noncoherent" (envelope detection at the
optimum threshold; Eb is the AVERAGE energy per bit).
Returns float64 with the shape of ebn0_db.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `modulation` | `str` | *required* |
| `ebn0_db` | `Any` | *required* |


**Returns:** `np.ndarray`



### `bit_error_rate(bits: 'Any', received: 'Any', max_shift: 'int' = 0, allow_inversion: 'bool' = False) -> 'BERResult'`

Count bit errors between transmitted ``bits`` and ``received``.

max_shift:       also try offsets of the received stream from -max_shift
                 to +max_shift and report the best (a demod that drops or
                 adds a few start-up symbols). 0 compares as given.
allow_inversion: also try the complemented received bits (BPSK/Costas
                 phase ambiguity).
Only the overlap is counted; with a shift that is fewer than len(bits).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `received` | `Any` | *required* |
| `max_shift` | `int` | `0` |
| `allow_inversion` | `bool` | `False` |


**Returns:** `BERResult`



### `bpsk_demod(iq: 'Any', normalize_phase: 'bool' = True) -> 'DemodResult'`

Demodulate binary phase-shift keying (coherent-ish). OUR code.

BPSK encodes bits as 0 or pi phase. With the carrier already at baseband and
roughly phase-aligned, the sign of the real part recovers the bits. This is
a SIMPLE demod: it assumes the signal is already carrier-aligned (no Costas
loop / carrier recovery). For captures with a residual carrier offset,
correct it first (see estimate_cfo / frequency_shift) -- the library does
not auto-recover the carrier.

normalize_phase: remove a CONSTANT phase offset first, by rotating by
-angle(mean(iq**2))/2. Squaring removes the data, so this works on any
bit pattern, but it cannot tell theta from theta + pi: an offset beyond
+/-90 degrees comes out inverted (all bits flipped). Resolve that with a
known preamble or use DBPSK. It does nothing for a frequency offset.

Returns DemodResult(bits, soft): bits uint8 (0/1), soft the real-part
decision statistic (useful for confidence / plotting a constellation).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `normalize_phase` | `bool` | `True` |


**Returns:** `DemodResult`



### `bpsk_modulate(bits: 'Any', samples_per_symbol: 'int' = 1, pulse_shaping: 'bool' = False, beta: 'float' = 0.35, span_symbols: 'int' = 8, pad_symbols: 'int' = 0) -> 'np.ndarray'`

BPSK: bit 1 -> +1, bit 0 -> -1 (phase 0 or pi). Inverse of bpsk_demod.

Carries one bit per symbol in the carrier phase. With pulse_shaping=False the
symbols are held rectangular (sps samples each); with pulse_shaping=True they
are RRC-shaped for a bandlimited spectrum (use a matched RRC filter on
receive). bpsk_demod recovers bits from the real part's sign: positive is
a 1, negative a 0 -- the mapping above is that convention, written out.

bits:               sequence of 0/1.
samples_per_symbol: samples per symbol (1 = one sample per symbol).
pulse_shaping:      RRC-shape the symbols if True.

Returns complex64 baseband.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | `1` |
| `pulse_shaping` | `bool` | `False` |
| `beta` | `float` | `0.35` |
| `span_symbols` | `int` | `8` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `build_frame(payload: 'Any', sync: 'Any | None' = None, preamble_bits: 'int' = 32) -> 'np.ndarray'`

Build a complete frame from a payload. Returns a bit array (0/1). OUR code.

Layout: [preamble][sync][length:1 byte][payload][crc16:2 bytes].
The length byte limits a single frame to 255 payload bytes; split larger
messages across frames yourself.

payload:        bytes-like (bytes, bytearray, or a list of ints 0..255).
sync:           the sync word bits (default DEFAULT_SYNC).
preamble_bits:  number of alternating preamble bits.

The CRC covers the length byte and the payload, so a receiver validates both.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `payload` | `Any` | *required* |
| `sync` | `Any | None` | `None` |
| `preamble_bits` | `int` | `32` |


**Returns:** `np.ndarray`



### `carrier_recovery(iq: 'Any', method: 'str' = 'costas', order: 'int' = 2, loop_bw: 'float' = 0.01, damping: 'float' = 0.707, diagnostics: 'bool' = False, csv_path: 'str | os.PathLike[str] | None' = None, lock_threshold: 'float' = 0.05) -> 'np.ndarray | tuple[np.ndarray, LoopDiagnostics]'`

Track and remove residual carrier phase/frequency offset. OUR code.

Returns a phase-corrected copy of iq (constellation de-rotated). With
diagnostics=True, returns (corrected, LoopDiagnostics). With csv_path set,
also writes the diagnostics CSV.

method:
  "costas"            : a Costas loop -- data-independent phase tracking.
                        order=2 for BPSK, order=4 for QPSK (the phase error
                        detector matches the modulation's symmetry).
  "decision_directed" : uses the nearest-symbol decision to form the error;
                        simpler, better at high SNR, needs order too.
loop_bw, damping: second-order loop filter parameters. Smaller loop_bw =
  slower but steadier lock. These are exposed on purpose.
order: 2 (BPSK-like) or 4 (QPSK-like) phase symmetry.

Measured behaviour at the defaults (loop_bw 0.01, damping 0.707), on clean
unit-rate symbols -- these numbers are pinned by tests/test_sync.py:
  pull-in range (CFO the loop acquires unaided): order 2 up to ~0.02
    cycles/sample, order 4 up to ~0.01 cycles/sample. Beyond that, remove
    the bulk of the offset first (estimate_cfo + frequency_shift) and let
    the loop clean up the residual.
  lock time for a 0.7 rad phase step: ~50 samples (order 2), ~200 (order 4).
  amplitude: the Costas detectors are normalized by the input rms, so the
    loop behaves identically at 0.01x and 100x full scale.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `method` | `str` | `'costas'` |
| `order` | `int` | `2` |
| `loop_bw` | `float` | `0.01` |
| `damping` | `float` | `0.707` |
| `diagnostics` | `bool` | `False` |
| `csv_path` | `str | os.PathLike[str] | None` | `None` |
| `lock_threshold` | `float` | `0.05` |


**Returns:** `np.ndarray | tuple[np.ndarray, LoopDiagnostics]`



### `channelize(iq: 'Any', sample_rate: 'float', offset_hz: 'float', channel_bw_hz: 'float', decim: 'int | None' = None, compensate_delay: 'bool' = True) -> 'tuple[np.ndarray, float]'`

Extract the single channel at offset_hz with bandwidth channel_bw_hz. OUR code.

channel_bw_hz is the FULL width of the channel (the filter keeps
+/- channel_bw_hz / 2 around offset_hz), as everywhere in the library.

tune -> lowpass -> decimate. Returns (channel_iq, new_sample_rate). decim
defaults to the largest integer that keeps the channel comfortably inside
the new Nyquist (new rate >= ~2.5x the channel bandwidth).

Delay: compensated by default -- output sample m is input time
m * decim, so the channel lines up with the capture it came from (and with
annotations, burst indices, or another channel extracted the same way).
With compensate_delay=False both stages are causal, as a real-time chain
would produce them: the channel filter (201 taps) delays by 100 input
samples and the decimator by a further 10 output samples.

Use this when you want one specific channel at an arbitrary offset/width.
For splitting the whole band into a uniform grid, use channelize_bank.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `offset_hz` | `float` | *required* |
| `channel_bw_hz` | `float` | *required* |
| `decim` | `int | None` | `None` |
| `compensate_delay` | `bool` | `True` |


**Returns:** `tuple[np.ndarray, float]`



### `channelize_bank(iq: 'Any', sample_rate: 'float', n_channels: 'int', decim: 'int | None' = None, taps_per_channel: 'int' = 12, compensate_delay: 'bool' = True) -> 'tuple[np.ndarray, float, np.ndarray]'`

Split the band into n_channels equal channels via a polyphase filterbank.

Produces N evenly-spaced channels each sample_rate/N wide, in one efficient
pass. Always returns the 3-tuple (channels, new_sample_rate, center_freqs)
-- a flag that changed the return arity was removed in 0.3.0:
    channels:     complex64 array of shape (n_channels, n_out_samples).
                  Row k is the channel centered at center_freqs[k].
    new_rate:     the per-channel output sample rate.
    center_freqs: the center frequency of each channel, in Hz relative to
                  the capture center, ordered low->high.

decim sets the sampling scheme (D = decim, must divide N):
    decim = n_channels (default)  -> critically sampled: each channel output
        at rate/N. Standard and most efficient. The channel's transition
        band (where the prototype rolls off, just outside +/- rate/2N)
        aliases back into the channel: a signal straddling a boundary is
        folded, not just attenuated.
    decim = n_channels // 2       -> oversampled by 2: output at rate/(N/2)
        per channel, so the transition band is carried unaliased and a
        channel can be filtered or re-centered downstream without the
        fold. Costs 2x the output samples. This is a true polyphase
        oversampled bank (the commutator advances D samples per frame and
        channel k is rotated by exp(-j*2*pi*k*m*D/N) per frame), not an
        interpolation of the critically-sampled output -- an earlier
        version did the latter, which added no alias protection.
Any divisor of N works; N and N//2 are the usual choices.

The prototype is a lowpass with cutoff at the channel half-width; taps_per_channel
sets its length (N * taps_per_channel taps total) -- more = sharper channel
edges, more compute.

Delay (compensate_delay):
    True (default) -> the prototype's group delay is removed: output
        frame m of every channel is input time m * decim, there are
        ceil(len(iq) / decim) frames, and row k equals "mix the input
        down by center_freqs[k], filter with the prototype centred,
        keep every decim-th sample" -- the same convention as
        ``channelize`` and ``decimate``, so the two can be compared or
        mixed sample for sample. (The prototype has an even number of
        taps, so "centred" carries the half-sample offset
        ``fir_apply_centered`` has for an even-length filter.)
    False -> the causal bank, as a streaming implementation produces it:
        frame m is referenced to input sample m * decim + N - 1 (the
        last sample of the m-th input block when decim = N), the content
        is later than that reference by the prototype's group delay,
        (N * taps_per_channel - 1) / 2 input samples, there are
        (len(iq) - N) // decim + 1 frames, and each channel carries a
        fixed phase offset (the constant part of the mixer phase is
        dropped).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `n_channels` | `int` | *required* |
| `decim` | `int | None` | `None` |
| `taps_per_channel` | `int` | `12` |
| `compensate_delay` | `bool` | `True` |


**Returns:** `tuple[np.ndarray, float, np.ndarray]`



### `cic_decimate(iq: 'Any', factor: 'int', stages: 'int' = 3, delay: 'int' = 1) -> 'np.ndarray'`

Cascaded integrator-comb decimator, unity DC gain. OUR code.

The multiplier-free decimator that FPGAs and SDR firmware use for large
rate changes: ``stages`` moving sums of length factor*delay, then keep
every ``factor``-th sample. Its response is |sinc|^stages: nulls at
every multiple of the output rate (where aliases would land), but a
passband droop (-0.7 dB at 1/8 of the output rate, -2.7 dB at 1/4 for 3
stages). Use it for the big first step and a short FIR (decimate, or
frequency_response to design a droop compensator) for the last 2-4x.
Computed as running sums in float64 (no integer wrap to manage).
Causal: delay of stages*(factor*delay - 1)/2 input samples.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `factor` | `int` | *required* |
| `stages` | `int` | `3` |
| `delay` | `int` | `1` |


**Returns:** `np.ndarray`



### `cma_equalize(symbols: 'Any', num_taps: 'int' = 11, mu: 'float' = 0.001, modulus: 'float | None' = None) -> 'EqualizerResult'`

Constant-modulus (Godard p=2) blind equalizer. OUR code.

Adapts so that |output|^2 approaches ``modulus`` (default 1, right for
any PSK; for 16-QAM use E|s|^4 / E|s|^2 = 1.32 in unit-power scale).
Phase-blind: the output can be rotated by any constant, so follow with
carrier_recovery (or resolve against a known preamble). The input is
scaled to unit rms first. mu around 1e-3..1e-2; too large diverges.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `num_taps` | `int` | `11` |
| `mu` | `float` | `0.001` |
| `modulus` | `float | None` | `None` |


**Returns:** `EqualizerResult`



### `compute_cal_offset(iq: 'Any', known_dbm: 'float', frequency_hz: 'float | None' = None, conditions: 'dict[str, Any] | None' = None, notes: 'str' = '', drift_warn_hz: 'float' = 5000000.0) -> 'Calibration'`

Derive a calibration from a measurement of a KNOWN-power reference.

Feed in `iq` captured from a calibrated source whose true power is
`known_dbm` (e.g. a signal generator set to -30 dBm), and this returns a
ready-to-use Calibration stamped with the conditions you pass:

    offset = known_dbm - power_dbfs(reference_iq)

Record the conditions honestly -- the offset is only valid at the gain and
frequency this reference was captured at. Example:

    cal = compute_cal_offset(ref_iq, known_dbm=-30.0,
                             frequency_hz=433.92e6,
                             conditions={"lna": 16, "vga": 20, "amp": False})
    cal.save("hackrf_433.cal.json")
    ...
    cal = Calibration.load("hackrf_433.cal.json")
    dbm = cal.power_dbm(capture, at_frequency_hz=433.92e6)

Returns a Calibration. The measurement should be on a steady reference tone;
a noisy or fluctuating source gives a noisy offset. Raises ValueError if
the reference capture is empty or all zeros: there is no power to compare
against, and the "offset" would be infinite or meaningless.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `known_dbm` | `float` | *required* |
| `frequency_hz` | `float | None` | `None` |
| `conditions` | `dict[str, Any] | None` | `None` |
| `notes` | `str` | `''` |
| `drift_warn_hz` | `float` | `5000000.0` |


**Returns:** `Calibration`



### `conv_encode(bits: 'Any', polys: 'Any' = (121, 91), constraint_length: 'int' = 7, terminate: 'bool' = True) -> 'np.ndarray'`

Convolutional encoder. Rate 1/len(polys); outputs are interleaved
(g0, g1, ... per input bit). Generators in the usual octal convention:
the MSB taps the current input. The default is the K = 7 (171, 133)
code. terminate=True appends K-1 zeros so the trellis ends in state 0
(``viterbi_decode(..., terminated=True)``).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `polys` | `Any` | `(121, 91)` |
| `constraint_length` | `int` | `7` |
| `terminate` | `bool` | `True` |


**Returns:** `np.ndarray`



### `convolve(a: 'Any', b: 'Any', mode: "Literal['full', 'same', 'valid']" = 'full') -> 'np.ndarray'`

Convolution of two signals. OUR code (thin, for a uniform API).

Unlike correlate, convolution does NOT conjugate -- it's the filtering
operation. Provided alongside correlate so the distinction is explicit and
both are first-class. Integer input is promoted to float64 first.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `a` | `Any` | *required* |
| `b` | `Any` | *required* |
| `mode` | `Literal['full', 'same', 'valid']` | `'full'` |


**Returns:** `np.ndarray`



### `correct_fm_cfo(iq: 'Any', sample_rate: 'float', cfo_hz: 'float | None' = None, **kwargs: 'Any') -> 'tuple[np.ndarray, float]'`

Remove a broadcast-FM carrier frequency offset. OUR code.

If ``cfo_hz`` is None it is measured with ``estimate_fm_cfo`` (any keyword
arguments are forwarded to it). The correction is a frequency shift by
``-cfo_hz`` -- ``frequency_shift(iq, sample_rate, -cfo_hz)`` -- which brings
the carrier back to center. Estimating and correcting are separated on
purpose (``estimate_fm_cfo`` never mutates data), and this is the
convenience that does both in one call for the common case.

Returns ``(corrected_iq, cfo_hz)`` so the applied correction is visible to
the caller. When the offset cannot be estimated (capture too short or rate
too low), returns the input unchanged with ``cfo_hz = 0.0``.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `cfo_hz` | `float | None` | `None` |
| `kwargs` (**kwargs) | `Any` | *required* |


**Returns:** `tuple[np.ndarray, float]`



### `correct_iq_imbalance(iq: 'Any', gain_db: 'float | None' = None, phase_deg: 'float | None' = None) -> 'np.ndarray'`

Remove I/Q gain and phase imbalance. OUR code.

Known imbalance (gain_db and phase_deg given, in add_iq_imbalance's
convention): the exact inverse,
``s = (conj(alpha)*r - beta*conj(r)) / (|alpha|^2 - |beta|^2)``.

Blind (both None): ``y = r + w*conj(r)`` with w chosen so that
``E[y^2] = 0``, the smaller root of
``conj(c)*w^2 + 2*P*w + c = 0`` (``c = E[r^2]``, ``P = E[|r|^2]``).
For a proper signal (``E[s^2] = 0``: QPSK, M-PSK for M > 2, QAM, FSK,
noise, any mix of signals at different frequencies) that removes the
image completely, whatever the carrier phase. The result is the true
signal times a complex constant close to 1 (an amplitude and rotation
that the rest of a receiver absorbs anyway).

Blind correction is WRONG for an improper signal: BPSK, OOK, AM, a lone
tone at 0 Hz -- their E[s^2] is not zero, and the correction would
"remove" part of the signal. A wideband capture with several signals is
proper even if one of them is BPSK. Remove DC first (remove_dc): a DC
offset is improper too.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `gain_db` | `float | None` | `None` |
| `phase_deg` | `float | None` | `None` |


**Returns:** `np.ndarray`



### `correlate(a: 'Any', b: 'Any', mode: "Literal['full', 'same', 'valid']" = 'full') -> 'np.ndarray'`

Cross-correlation of two signals, conjugation handled correctly. OUR code.

np.correlate already conjugates its second argument for complex input -- a
well-known footgun (conjugating it yourself double-conjugates and breaks the
result). This wrapper exists so that subtlety lives in ONE place. Returns
the complex cross-correlation; take np.abs for a magnitude.

mode: "full", "same", or "valid" (as numpy). Integer input is promoted to
float64 first, so int8/int16 samples cannot overflow.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `a` | `Any` | *required* |
| `b` | `Any` | *required* |
| `mode` | `Literal['full', 'same', 'valid']` | `'full'` |


**Returns:** `np.ndarray`



### `crc16(data: 'Any') -> 'int'`

CRC-16/CCITT-FALSE over a bytes-like input. OUR code.

A standard 16-bit CRC (poly 0x1021, init 0xFFFF). Used to detect whether a
received payload is intact. Not cryptographic -- just error detection.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `data` | `Any` | *required* |


**Returns:** `int`



### `cw_decode(bits: 'Any', samples_per_symbol: 'float') -> 'str'`

Decode Morse (CW) from a sliced on/off stream. OUR code.

CW is on-off keying at audio rates: a "dit" is one unit on, a "dah" is three
units on, with one-unit gaps inside a character, three-unit gaps between
characters, and seven-unit gaps between words. Given a 0/1 stream and the
unit length (samples_per_symbol = one dit), this groups the on/off runs into
dits/dahs and gaps, then looks up the characters.

Front end: get the on/off stream from ook_envelope + ook_slice on a
tone-filtered capture, and estimate samples_per_symbol from the shortest
"on" run (one dit). Returns the decoded text string.

Honest note: CW timing is famously loose (hand-keyed sending varies), so the
unit estimate and the dit/dah threshold may need tuning on real signals.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `float` | *required* |


**Returns:** `str`



### `cw_encode(text: 'str', samples_per_symbol: 'int') -> 'np.ndarray'`

Key a text message as Morse (CW): the on/off stream. Inverse of cw_decode.

Standard (PARIS) timing, in units of one dit: dit 1 on, dah 3 on, 1 off
inside a character, 3 off between characters, 7 off between words. The
result is a uint8 0/1 array with samples_per_symbol samples per unit,
starting with the first dit or dah and ending with the last; add silence
around it as needed. Speed: a dit of 1.2 / wpm seconds is wpm words per
minute, so samples_per_symbol = sample_rate * 1.2 / wpm.

To transmit: multiply a carrier by it (CW, for an SSB/CW receiver), or
multiply an audio tone by it and fm_modulate that (MCW, which an FM
receiver hears as a keyed tone).

text: letters, digits and the punctuation cw_decode knows (. , ? / ! + =),
      case-insensitive; any run of whitespace is one word gap. Anything
      else raises ValueError naming the character.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `text` | `str` | *required* |
| `samples_per_symbol` | `int` | *required* |


**Returns:** `np.ndarray`



### `dbpsk_demod(symbols: 'Any') -> 'DemodResult'`

Demodulate differential BPSK. OUR code.

Differential PSK encodes bits in phase CHANGES between consecutive symbols,
not absolute phase. That's the whole point: it needs NO carrier recovery,
because a constant phase offset cancels when you compare adjacent symbols.
This makes it robust and a good fit for block processing.

Takes symbol-spaced samples (one per symbol -- use symbol_sync first if you
have oversampled data). A bit is 0 if the phase barely changed, 1 if it
flipped by ~pi. Returns (bits, soft) where soft is the real part of the
differential product (sign gives the bit, magnitude gives confidence).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |


**Returns:** `DemodResult`



### `dbpsk_modulate(bits: 'Any', samples_per_symbol: 'int' = 1, pulse_shaping: 'bool' = False, beta: 'float' = 0.35, span_symbols: 'int' = 8, pad_symbols: 'int' = 0) -> 'np.ndarray'`

Differential BPSK: bit 1 flips the phase by pi, bit 0 keeps it.
A reference symbol (phase 0) goes first, so N bits give N + 1 symbols;
dbpsk_demod returns the N bits from them. Needs no carrier phase on
receive.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | `1` |
| `pulse_shaping` | `bool` | `False` |
| `beta` | `float` | `0.35` |
| `span_symbols` | `int` | `8` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `decimate(iq: 'Any', factor: 'int', half_len: 'int' = 10, compensate_delay: 'bool' = True) -> 'np.ndarray'`

Lowpass then keep every ``factor``-th sample. OUR code (via resample).

Delay: compensated by default -- output sample m is input time
m * factor. With compensate_delay=False the output is the causal
filter's, later by half_len output samples (see resample_poly).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `factor` | `int` | *required* |
| `half_len` | `int` | `10` |
| `compensate_delay` | `bool` | `True` |


**Returns:** `np.ndarray`



### `deemphasis(audio: 'Any', sample_rate: 'float', tau_us: 'float' = 75.0) -> 'np.ndarray'`

Single-pole de-emphasis filter for broadcast FM audio. OUR code.

Broadcast FM pre-emphasizes high frequencies before transmission; the
receiver must de-emphasize them back with a one-pole lowpass whose corner
is 1/(2*pi*tau). See deemphasis_coefficients for the discretization.
tau_us: time constant (75 us in the Americas/Korea, 50 us elsewhere).

Returns float64 audio the same length as the input. Stateless (zero
initial conditions); StreamingDeemphasis carries the filter state across
blocks.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `audio` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `tau_us` | `float` | `75.0` |


**Returns:** `np.ndarray`



### `descramble(bits: 'Any', taps: 'Any' = (7, 4), seed: 'Any' = None) -> 'np.ndarray'`

Inverse of ``scramble``: x[n] = y[n] XOR y[n - d1] XOR ... A wrong
seed only corrupts the first m (= max tap) bits.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `taps` | `Any` | `(7, 4)` |
| `seed` | `Any` | `None` |


**Returns:** `np.ndarray`



### `design_bandpass(sample_rate: 'float', low_hz: 'float', high_hz: 'float', num_taps: 'int' = 101, window: 'Any' = 'hamming') -> 'np.ndarray'`

Design a bandpass FIR passing low_hz..high_hz. Returns tap coefficients.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `sample_rate` | `float` | *required* |
| `low_hz` | `float` | *required* |
| `high_hz` | `float` | *required* |
| `num_taps` | `int` | `101` |
| `window` | `Any` | `'hamming'` |


**Returns:** `np.ndarray`



### `design_bandstop(sample_rate: 'float', low_hz: 'float', high_hz: 'float', num_taps: 'int' = 101, window: 'Any' = 'hamming') -> 'np.ndarray'`

Design a bandstop FIR rejecting low_hz..high_hz. Returns tap coefficients.

Real taps, so on complex IQ it rejects the band at BOTH +f and -f. To
remove a single interferer at one frequency of a complex signal, use
``notch`` instead. The length is made odd if it is not (a bandstop must
pass Nyquist, which an even-length linear-phase FIR cannot).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `sample_rate` | `float` | *required* |
| `low_hz` | `float` | *required* |
| `high_hz` | `float` | *required* |
| `num_taps` | `int` | `101` |
| `window` | `Any` | `'hamming'` |


**Returns:** `np.ndarray`



### `design_highpass(sample_rate: 'float', cutoff_hz: 'float', num_taps: 'int' = 101, window: 'Any' = 'hamming') -> 'np.ndarray'`

Design a highpass FIR. Returns tap coefficients.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `sample_rate` | `float` | *required* |
| `cutoff_hz` | `float` | *required* |
| `num_taps` | `int` | `101` |
| `window` | `Any` | `'hamming'` |


**Returns:** `np.ndarray`



### `design_iir(sample_rate: 'float', cutoff_hz: 'Any', order: 'int' = 4, btype: 'str' = 'lowpass', ftype: 'str' = 'butter', ripple_db: 'float' = 1.0, stop_db: 'float' = 60.0) -> 'np.ndarray'`

Design an IIR filter as second-order sections. Returns an (n, 6) SOS array.

cutoff_hz: one edge (lowpass/highpass) or [low, high] (bandpass/bandstop).
           What the edge means depends on the type (scipy's convention):
           the -3 dB point for "butter" and "bessel"; the end of the
           ripple band (-ripple_db) for "cheby1" and "ellip"; the START
           of the stopband (-stop_db) for "cheby2", whose passband
           therefore ends below cutoff_hz.
order:     filter order (per edge for band filters, as in scipy).
ftype:     "butter" (maximally flat), "cheby1" (passband ripple_db),
           "cheby2" (stopband stop_db down), "ellip" (both: the sharpest
           for an order), "bessel" (flattest group delay).

Second-order sections, not (b, a) polynomials: a high-order filter in
polynomial form loses its poles to rounding (an 8th-order Butterworth
at 1 % of the sample rate is already unstable as (b, a)). Apply with
``iir_apply`` / ``iir_apply_zero_phase``, inspect with
``frequency_response``.

An IIR does far more per tap than an FIR, at the price of a nonlinear
phase (a delay that varies with frequency). Prefer an FIR when the
signal's phase matters (digital symbols, stereo) and an IIR for cheap,
sharp audio or envelope filtering.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `sample_rate` | `float` | *required* |
| `cutoff_hz` | `Any` | *required* |
| `order` | `int` | `4` |
| `btype` | `str` | `'lowpass'` |
| `ftype` | `str` | `'butter'` |
| `ripple_db` | `float` | `1.0` |
| `stop_db` | `float` | `60.0` |


**Returns:** `np.ndarray`



### `design_lowpass(sample_rate: 'float', cutoff_hz: 'float', num_taps: 'int' = 101, window: 'Any' = 'hamming') -> 'np.ndarray'`

Design a lowpass FIR. Returns tap coefficients (numpy array).

sample_rate: Hz. First, as everywhere in the library: the sample rate
             comes before any frequency argument.
cutoff_hz:   passband edge in Hz.
num_taps:    filter length (odd recommended for a linear-phase Type-I FIR).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `sample_rate` | `float` | *required* |
| `cutoff_hz` | `float` | *required* |
| `num_taps` | `int` | `101` |
| `window` | `Any` | `'hamming'` |


**Returns:** `np.ndarray`



### `detect_peak(signal: 'Any', template: 'Any', threshold: 'float | None' = None) -> 'tuple[int | None, float]'`

Run a matched filter and return the best-match index (and its value).

threshold: if given, returns (index, value) only when the peak exceeds it,
else (None, value). Without a threshold, always returns the argmax.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `signal` | `Any` | *required* |
| `template` | `Any` | *required* |
| `threshold` | `float | None` | `None` |


**Returns:** `tuple[int | None, float]`



### `differential_decode(bits: 'Any', initial: 'int' = 0) -> 'np.ndarray'`

x[n] = y[n] XOR y[n-1], with y[-1] = initial. Inverse of
differential_encode, and indifferent to the stream being inverted (only
the first bit, which depends on ``initial``, changes).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `initial` | `int` | `0` |


**Returns:** `np.ndarray`



### `differential_encode(bits: 'Any', initial: 'int' = 0) -> 'np.ndarray'`

y[n] = y[n-1] XOR x[n], with y[-1] = initial. Same length as bits.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `initial` | `int` | `0` |


**Returns:** `np.ndarray`



### `dqpsk_demod(symbols: 'Any') -> 'DemodResult'`

Demodulate differential QPSK. OUR code.

The QPSK analogue of DBPSK: 2 bits per symbol encoded in the phase CHANGE
(one of four ~90-degree steps), so it also needs no carrier recovery. Takes
symbol-spaced samples; returns (bits, phase_diffs) where bits is a uint8
array (2 per symbol, MSB first) and phase_diffs are the raw differential
angles for inspection.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |


**Returns:** `DemodResult`



### `dqpsk_modulate(bits: 'Any', samples_per_symbol: 'int' = 1, pulse_shaping: 'bool' = False, beta: 'float' = 0.35, span_symbols: 'int' = 8, pad_symbols: 'int' = 0) -> 'np.ndarray'`

Differential QPSK: each Gray-coded bit pair is a phase STEP of
0 / +90 / 180 / -90 degrees (00, 01, 11, 10), dqpsk_demod's convention.
A reference symbol goes first (N bits -> N/2 + 1 symbols).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | `1` |
| `pulse_shaping` | `bool` | `False` |
| `beta` | `float` | `0.35` |
| `span_symbols` | `int` | `8` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `dsb_sc_demod(iq: 'Any', sample_rate: 'float', bfo_hz: 'float' = 0.0) -> 'np.ndarray'`

Demodulate double-sideband suppressed-carrier (DSB-SC). OUR code.

DSB-SC is AM with the carrier removed -- both sidebands, no carrier spike.
With the carrier suppressed there's no envelope to follow, so recovery needs
a coherent reference. For a complex baseband capture centered on the
(suppressed) carrier, the real part IS the message (the two sidebands beat
back together). A bfo_hz shift fine-tunes if the center is slightly off.

This is the conceptual midpoint between AM (carrier present, envelope) and
SSB (one sideband): DSB-SC keeps both sidebands but drops the carrier.
Returns the real demodulated message.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `bfo_hz` | `float` | `0.0` |


**Returns:** `np.ndarray`



### `dsss_despread(iq: 'Any', code: 'Any', samples_per_chip: 'int' = 1) -> 'np.ndarray'`

Despread a DSSS signal using a KNOWN spreading code. OUR code.

Multiplies the signal by the (time-aligned) spreading code and integrates
over each code period to recover the underlying data symbols. This is the
correlation-with-known-code approach -- it works because the code correlates
with itself and averages noise/interference down.

code: the spreading sequence (e.g. a PN sequence), as +/-1 or complex chips.
samples_per_chip: how many signal samples per code chip (if oversampled).

Returns the despread data symbols (one per full code period). You must
provide the code and rough alignment -- the library does not search for an
unknown code (that's out of scope). For alignment search, slide the code
with core.correlate and pick the peak.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `code` | `Any` | *required* |
| `samples_per_chip` | `int` | `1` |


**Returns:** `np.ndarray`



### `edges(bits: 'Any') -> 'tuple[np.ndarray, np.ndarray, np.ndarray]'`

Indices where a 0/1 stream transitions, and the run lengths. OUR code.

Returns (transition_indices, run_lengths, run_values): the sample index of
each transition, how many samples each run lasted, and whether that run was
0 or 1. The building block for recovering symbol timing from a sliced
on/off stream.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |


**Returns:** `tuple[np.ndarray, np.ndarray, np.ndarray]`



### `estimate_cfo(iq: 'Any', sample_rate: 'float', nfft: 'int | None' = None) -> 'float'`

Estimate a signal's carrier frequency offset from band center. OUR code.

Finds the dominant spectral component -- where the signal actually sits
relative to 0 Hz. This MEASURES the offset; it does NOT apply any
correction (correcting would change the data, and that's the user's call --
pass the result to frequency_shift / tune_to_baseband if you want to
correct). Returns the offset in Hz.

For a clean single-carrier signal this is just the FFT peak. For modulated
signals it estimates the spectral centroid of the strongest region. The
whole input is used: the power spectrum is averaged over consecutive
nfft-sample segments (default nfft: 8192, or the input length if shorter),
so a carrier that appears late in a capture is still found.

NOT for FSK. An FSK burst's strongest components are the mark/space tones
at +/-deviation_hz, so this returns roughly +/-deviation, NOT the carrier
offset -- and "correcting" with it moves the whole signal by a deviation,
which is worse than no correction. For FSK, threshold at the offset
directly instead: fsk_demod(iq, fs, threshold_hz="auto") uses the
amplitude-weighted mean of the instantaneous frequency, which IS the
offset when mark/space time is roughly balanced.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `nfft` | `int | None` | `None` |


**Returns:** `float`



### `estimate_fm_cfo(iq: 'Any', sample_rate: 'float', *, channel_bw_hz: 'float' = 200000.0, trim_hz: 'float | None' = None) -> 'float | None'`

Estimate a broadcast-FM capture's carrier frequency offset, in Hz.

Method: the phase discriminator's DC term. Under a constant carrier
offset df, ``angle(x[n] * conj(x[n-1]))`` picks up that same df at every
sample, while the program audio (the wanted FM message) averages to zero
over a long window. So the MEAN of the demodulated instantaneous frequency
IS the carrier offset. This is the fine, accurate estimator for FM, and is
distinct from ``estimate_cfo``: that one finds where energy sits in the
passband (a coarse, spread-out measurement for a wideband FM signal),
whereas this recovers the sub-kHz crystal offset a real receiver must
correct.

The capture is channelized (lowpass + decimate to the FM channel) before
discriminating, for exactly the reason ``fm_pilot_excess_db`` documents: a
discriminator fed the full capture bandwidth is dominated by out-of-channel
noise and adjacent stations, and the mean of that is meaningless. On the
channelized signal the mean is the offset.

Why NOT the 19 kHz pilot: with a differential discriminator a carrier
offset adds a DC term but does NOT move the pilot -- differentiation is
invariant to a constant frequency shift -- so the pilot's position carries
no CFO information (a tempting shortcut -- "just read the CFO off the
pilot" -- that does not work). The pilot's real role here is a presence gate: confirm a
station is actually there with ``fm_pilot_excess_db`` before trusting this
number, because the mean of noise is not a carrier offset.

Args:
    channel_bw_hz: FULL width of the FM channel in Hz (200 kHz for
        broadcast FM: ~100 kHz either side of the carrier) -- the same
        meaning as in ``channelize`` and ``capture_health``. Used for the
        minimum-rate check and to size the click trim; the channel filter
        itself is fixed for broadcast FM.
    trim_hz: discriminator "clicks" (phase wraps in deep fades / low SNR)
        are impulsive outliers that bias a plain mean. Samples whose
        demodulated frequency exceeds trim_hz in magnitude are dropped
        before averaging. Default 0.75 * channel_bw_hz keeps the full +/-75 kHz
        deviation swing while rejecting the near-+/-Nyquist click spikes.
        Pass 0 to disable trimming.

Returns the offset in Hz (positive = the signal sits above the tuned
center), or None when the capture is too short or the rate too low to
channelize to the FM channel.

OUR code.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `channel_bw_hz` | `float` | `200000.0` |
| `trim_hz` | `float | None` | `None` |


**Returns:** `float | None`



### `estimate_symbol_rate(bits: 'Any', sample_rate: 'float', min_run: 'int' = 2) -> 'tuple[float, float]'`

Estimate samples-per-symbol from the run lengths in a sliced stream.

The shortest on/off run is (usually) one symbol period. OUR code. Returns
(samples_per_symbol, symbol_rate_hz).

Robustness: a single glitch sample (from noise or a demod transient at a
symbol boundary) creates a spurious 1-sample run that would fool a naive
"minimum run" estimate. So we DISCARD runs shorter than min_run, then take a
low percentile of what remains as the symbol period -- stable against a few
outliers while still finding the shortest real symbol. Raise min_run if your
capture is very noisy; lower it (to 1) only for pristine synthetic data.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `min_run` | `int` | `2` |


**Returns:** `tuple[float, float]`



### `fhss_detect_hops(iq: 'Any', sample_rate: 'float', nfft: 'int' = 256, overlap: 'float' = 0.5, center_freq: 'float' = 0.0) -> 'tuple[np.ndarray, np.ndarray]'`

Detect frequency hops: the dominant frequency per time slice. OUR code.

For an FHSS signal, computes a spectrogram and reports, for each time slice,
where the energy is -- i.e. which channel the hopper is in at that moment.
This TRACKS hops you can see; it does NOT decode the data or know the hop
sequence (out of scope). Pair it with core.spectrogram to SEE the hops.

Returns (times, hop_freqs) where hop_freqs[i] is the peak frequency (Hz,
offset by center_freq) during time slice times[i].


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `nfft` | `int` | `256` |
| `overlap` | `float` | `0.5` |
| `center_freq` | `float` | `0.0` |


**Returns:** `tuple[np.ndarray, np.ndarray]`



### `find_bursts(iq: 'Any', sample_rate: 'float | None' = None, threshold: 'float | None' = None, min_gap: 'int' = 0, min_len: 'int' = 1) -> 'list[tuple[int, int]]'`

Find where signal energy is present: burst start/stop indices. OUR code.

Thresholds the magnitude envelope and returns the spans where it's above the
threshold -- "where is the signal?" for packet/burst captures. The decoder
examples did this ad-hoc; this is the reusable version.

threshold: envelope level for "on". If None, uses the midpoint between the
           envelope's 1st percentile (the noise floor) and its peak. The
           floor is a low PERCENTILE, not the median, deliberately: the
           median is only the noise floor when the record is mostly noise.
           On a capture dominated by one long burst (a triggered packet
           capture), the median IS the signal level, and a median-based
           threshold lands above the signal and shreds one burst into
           fragments. The percentile floor handles both regimes, as long
           as at least ~1% of the record is signal-free. If your record
           has NO quiet samples at all, or bursts sit near the noise
           level, set threshold explicitly -- an automatic threshold is a
           convenience, not a measurement.
min_gap:   merge bursts separated by fewer than this many samples (bridges
           brief dropouts within one packet).
min_len:   discard bursts shorter than this (rejects noise blips).

Returns a list of (start, stop) sample-index pairs (stop exclusive). If
sample_rate is given, also accepts/returns nothing different -- indices are
always in samples (convert to time yourself: start/sample_rate).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float | None` | `None` |
| `threshold` | `float | None` | `None` |
| `min_gap` | `int` | `0` |
| `min_len` | `int` | `1` |


**Returns:** `list[tuple[int, int]]`



### `find_frames(bits: 'Any', sync: 'Any | None' = None, max_sync_errors: 'int' = 2) -> 'list[dict[str, Any]]'`

Find and validate frames in a recovered bit stream. OUR code.

Searches for the sync word (allowing up to max_sync_errors bit mismatches,
since recovered bits may have errors), then reads the length byte, payload,
and CRC after each match. Returns a list of dicts, one per frame found:

    {"payload": bytes, "crc_ok": bool, "bit_offset": int}

crc_ok tells you whether the payload survived intact -- the basis for an ACK.
Frames with a bad length read or running off the end of the buffer are
skipped. After a frame whose CRC VERIFIES, the scan steps past its whole
body so a sync-like pattern inside the payload is not reported again.
After a match whose CRC FAILS, the scan advances one bit: the match may
have been a near-miss on random bits with a plausible length byte, and the
real frame may begin inside the body it claimed. (Stepping past every
claimed body, as an earlier version did, lost 2% of real frames at the
default tolerance when preceded by noise.) A consequence: one corrupted
real frame can be reported more than once at nearby offsets, all with
crc_ok False -- consumers act on crc_ok, so this costs a duplicate NAK
at most.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `sync` | `Any | None` | `None` |
| `max_sync_errors` | `int` | `2` |


**Returns:** `list[dict[str, Any]]`



### `fir_apply(iq: 'Any', taps: 'Any') -> 'np.ndarray'`

Apply an FIR filter to a signal by direct convolution. OUR code.

Equivalent to ``scipy.signal.lfilter(taps, [1.0], iq)`` but implemented
here as a full convolution (then truncated to the input length) so the
filtering operation is the library's own. Works on real or complex input;
complex IQ is filtered as a whole (numpy.convolve handles complex).

Returns an array the same length as ``iq`` (the causal 'full' convolution
truncated to the first len(iq) samples -- matching lfilter's output).

Delay: NOT compensated. This is the causal filter, so a linear-phase FIR
delays the signal by (len(taps) - 1) / 2 samples and the last that many
samples of the response fall off the end. Use ``fir_apply_centered`` for
output time-aligned with the input. (Two functions rather than a flag,
because the causal form is the one a streaming chain can reproduce:
``StreamingFIR`` matches this function, not the centered one.)


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `taps` | `Any` | *required* |


**Returns:** `np.ndarray`



### `fir_apply_centered(iq: 'Any', taps: 'Any') -> 'np.ndarray'`

Apply an FIR with the group delay removed (zero-phase alignment).

A linear-phase FIR of length L delays the signal by (L-1)/2 samples. For
analysis where you want the output time-aligned with the input, this
returns the centered part of the convolution, trimming the delay.

The output always has exactly len(iq) samples. (numpy's mode="same"
returns max(len(iq), len(taps)) samples, so an input shorter than the
filter would come back longer than it went in.)


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `taps` | `Any` | *required* |


**Returns:** `np.ndarray`



### `fm_demod(iq: 'Any', sample_rate: 'float | None' = None, deviation_hz: 'float | None' = None) -> 'np.ndarray'`

Demodulate frequency modulation via the phase discriminator. OUR code.

FM carries the message in instantaneous frequency, so demod IS the
instantaneous frequency (see instantaneous_frequency). Returns a real array.

If deviation_hz and sample_rate are both given, the output is scaled by the
peak deviation to give roughly normalized audio (a tone deviation_hz off
center reads 1.0); with neither it returns raw radians/sample. Giving one
without the other is an error: the deviation is in Hz, so it cannot scale
a rad/sample output, and an earlier version silently returned rad/sample
in that case -- the caller then had audio ~1e5 times too quiet and no
indication why.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float | None` | `None` |
| `deviation_hz` | `float | None` | `None` |


**Returns:** `np.ndarray`



### `fm_modulate(message: 'Any', sample_rate: 'float', deviation_hz: 'float') -> 'np.ndarray'`

FM-modulate a real message into IQ. Inverse of fm_demod. OUR code.

Frequency modulation encodes the message in the carrier's instantaneous
frequency: the IQ phase is the running integral of the message, scaled by
the deviation. fm_demod recovers it by differentiating the phase.

message:      real-valued message, expected roughly in [-1, 1].
sample_rate:  sample rate in Hz.
deviation_hz: peak frequency deviation (must match the demod's deviation_hz).

Returns unit-magnitude complex64 IQ (FM is constant-envelope).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `message` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `deviation_hz` | `float` | *required* |


**Returns:** `np.ndarray`



### `fm_stereo_decode(composite: 'Any', sample_rate: 'float', pilot_hz: 'float' = 19000.0, audio_bw_hz: 'float' = 15000.0, pilot_bw_hz: 'float' = 1000.0) -> 'tuple[np.ndarray, np.ndarray]'`

Recover left/right audio from a demodulated FM stereo composite. OUR code.

The input is the MPX baseband -- the real output of ``fm_demod`` at the
composite rate (>= ~120 kHz so the 38 kHz subcarrier survives), BEFORE
de-emphasis and audio resampling. Broadcast FM stereo carries:

    composite = (L+R)  +  (L-R)*sin(2*w_p*t)  +  pilot*sin(w_p*t)  [+ RDS]

where w_p is the 19 kHz pilot. (L+R) is the mono sum at baseband (0-15
kHz); (L-R) is a DSB-SC subcarrier centered at 38 kHz -- exactly twice the
pilot, and phase-locked to it, which is the whole point of transmitting
the pilot. The phase relationship is fixed by the broadcast standard
(47 CFR 73.322, ITU-R BS.450): the subcarrier crosses zero going positive
at every zero crossing of the pilot, i.e. sin(2wt) against sin(wt).
Decoding:

  1. Bandpass the pilot at 19 kHz.
  2. Double its phase to synthesize a UNIT-amplitude 38 kHz reference
     locked to the subcarrier -- from the pilot's analytic phase, not by
     squaring (squaring leaves the amplitude and a DC term to clean up).
     Phase-locking is what makes the coherent detection below work; a
     free-running 38 kHz oscillator would drift and scramble L-R.
  3. Coherent-detect the subcarrier: multiply the composite by the 38 kHz
     reference and lowpass to the audio band. 2 * <mpx * sin(2wt)>
     recovers (L-R).
  4. Lowpass the composite directly for (L+R).
  5. Matrix: L = ((L+R) + (L-R)) / 2, R = ((L+R) - (L-R)) / 2.

Returns (left, right), each real, same length and rate as ``composite``.
The absolute scale matches ``fm_demod``'s (both are unnormalized); feed
each channel through ``deemphasis`` and resample to the WAV rate exactly
as the mono path does, then normalize on write.

De-emphasis is deliberately NOT applied here: it is a separate, opt-in
stage (like everywhere else in this library), and applying it before the
matrix would be wrong -- the subcarrier must be detected first.

If the pilot is weak or absent (a mono broadcast, NBFM, or noise), the
recovered (L-R) is just noise and L ~ R ~ mono; check
``fm_pilot_excess_db`` first when you need to know whether stereo is
actually present rather than decoding unconditionally.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `composite` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `pilot_hz` | `float` | `19000.0` |
| `audio_bw_hz` | `float` | `15000.0` |
| `pilot_bw_hz` | `float` | `1000.0` |


**Returns:** `tuple[np.ndarray, np.ndarray]`



### `frequency_response(filt: 'Any', sample_rate: 'float', n: 'int' = 1024) -> 'FrequencyResponse'`

Response of FIR taps (1-D) or IIR second-order sections ((n, 6)).

For checking a design before using it: where the passband ends, how far
down the stopband is, how much the delay varies across the band.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `filt` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `n` | `int` | `1024` |


**Returns:** `FrequencyResponse`



### `frequency_shift(iq: 'Any', sample_rate: 'float', shift_hz: 'float') -> 'np.ndarray'`

Shift a complex signal up (positive) or down (negative) in frequency.

Multiplies by exp(j*2*pi*shift*t). To bring a signal at offset f to
baseband (0 Hz), pass shift_hz = -f.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `shift_hz` | `float` | *required* |


**Returns:** `np.ndarray`



### `from_db(db: 'Any', *, power: 'bool' = True) -> 'np.ndarray'`

Inverse of to_db: dB back to a linear value.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `db` | `Any` | *required* |
| `power` | `bool` | `True` |


**Returns:** `np.ndarray`



### `fsk_demod(iq: 'Any', sample_rate: 'float', threshold_hz: 'float | str | None' = 0.0, smooth_samples: 'int' = 0, channel_bw_hz: 'float | None' = None) -> 'np.ndarray'`

Demodulate 2-level frequency-shift keying. OUR code.

FSK encodes bits as two frequencies (a "mark" and a "space"). Demod is the
instantaneous frequency, then a threshold: above threshold_hz -> 1, below
-> 0. With the default threshold 0, it splits on the sign of the frequency
deviation (correct when the two tones straddle the center frequency, which
is the common case after tuning to baseband).

threshold_hz: the mark/space decision frequency. Two real radios never
    share an oscillator, so a carrier frequency offset (crystal ppm --
    easily +/-10-20 kHz at 433 MHz between two SDRs) shifts BOTH tones and
    biases the fixed 0 Hz split. Pass None (the library's spelling of
    "decide it from the data", as in ook_slice / find_bursts; the string
    "auto" is accepted as a synonym) to threshold at the
    amplitude^2-weighted mean of the instantaneous frequency instead: with
    roughly balanced mark/space time (any frame with an alternating
    preamble qualifies) that mean IS the offset, so the split self-centers.
    The weighting means silence around a burst contributes ~nothing.
    NOTE: do not use estimate_cfo for this -- it finds the strongest
    spectral tone, which for FSK is +/-deviation, not the offset.
smooth_samples: if > 1, moving-average the instantaneous frequency over
    this many samples before slicing (a cheap matched-filter stand-in;
    ~samples_per_symbol/2 is a good value). The raw per-sample frequency
    is noisy, and this is the difference between decoding and not at
    moderate SNR. Off by default -- the per-sample output stays exact.
channel_bw_hz: if given, lowpass the IQ to +/- channel_bw_hz/2 before
    the discriminator. The discriminator sees all the noise in the
    sample rate otherwise, and smoothing its output cannot undo that.
    Use the signal's Carson bandwidth, 2*(deviation + symbol_rate/2).
    Measured against noncoherent-FSK theory at 8 samples/symbol with
    smooth_samples=8 (tests/test_ber_theory.py): about 6 dB worse
    without the filter (BER 6e-3 at 14 dB Eb/N0, theory 2e-6), on theory
    with it (BER 1.8e-4 at 12 dB, theory 1.8e-4).

Returns a uint8 per-sample bit stream (length len(iq)-1); feed to the
timing helpers (sample_symbols for hardware captures with unknown delay,
or estimate_symbol_rate / slice_to_symbols) to get symbols. Covers
GFSK/MSK well enough for typical ISM-band sensors and pagers.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `threshold_hz` | `float | str | None` | `0.0` |
| `smooth_samples` | `int` | `0` |
| `channel_bw_hz` | `float | None` | `None` |


**Returns:** `np.ndarray`



### `fsk_demod_nlevel(iq: 'Any', sample_rate: 'float', n_levels: 'int' = 4, thresholds: 'Any | None' = None, smooth_samples: 'int' = 0, channel_bw_hz: 'float | None' = None) -> 'np.ndarray'`

Demodulate N-level FSK (4-FSK, etc.) and CPFSK. OUR code.

Generalizes 2-FSK: instead of a single 0-threshold on instantaneous
frequency, it slices the frequency into n_levels bands. Used by 4-FSK
(DMR, P25, some pagers). CPFSK recovers the same way -- the continuous
phase is a transmit-side property; the receiver still reads instantaneous
frequency.

thresholds: explicit frequency band centers (Hz); when given they define
    the level count and n_levels is ignored. If None, the centers are
    the means of n_levels clusters of the instantaneous frequency (1-D
    k-means), so noise excursions do not stretch them as an evenly
    spread range would.
smooth_samples: if > 1, moving-average the instantaneous frequency over
    this many samples before slicing -- the same cheap matched-filter
    stand-in fsk_demod offers for the 2-level case, and it matters MORE
    here: N-level slicing packs the decision bands closer together, so the
    per-sample discriminator noise that a 2-level sign test shrugs off
    will scatter symbols across adjacent bands. ~samples_per_symbol/2 is a
    good value. When None thresholds are used, the band centers are
    computed from the SMOOTHED frequency too, so the bands match what
    is being sliced. Off by default -- the per-sample output stays exact.
channel_bw_hz: lowpass the IQ to +/- channel_bw_hz/2 first, as in
    fsk_demod (Carson: 2*(max deviation + symbol_rate/2)).

Returns per-sample symbol indices 0..n_levels-1.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `n_levels` | `int` | `4` |
| `thresholds` | `Any | None` | `None` |
| `smooth_samples` | `int` | `0` |
| `channel_bw_hz` | `float | None` | `None` |


**Returns:** `np.ndarray`



### `fsk_modulate(bits: 'Any', sample_rate: 'float', samples_per_symbol: 'int', deviation_hz: 'float', pad_symbols: 'int' = 0) -> 'np.ndarray'`

Binary FSK: bit selects one of two frequencies. Inverse of fsk_demod.

Bit 1 -> +deviation_hz, bit 0 -> -deviation_hz, encoded as a continuous-phase
frequency shift (CPFSK -- the phase is integrated so there are no jumps,
which keeps the spectrum clean). fsk_demod recovers bits from the
instantaneous frequency's sign.

bits:               sequence of 0/1.
sample_rate:        sample rate in Hz.
samples_per_symbol: samples per bit.
deviation_hz:       frequency shift magnitude (match the demod's threshold).
pad_symbols:        symbols of silence appended to EACH end of the burst
                    (default 0: exact legacy output). The first/last
                    symbols of an unpadded burst sit flush against the
                    buffer edges, where instantaneous-frequency and filter
                    edge effects corrupt them -- a loopback at zero delay
                    hides this; any real capture (arbitrary delay, burst
                    embedded in noise) exposes it. Use >= 4 for anything
                    leaving a same-buffer loopback.

Returns complex64 IQ, unit magnitude within the burst (FSK is
constant-envelope); the pad regions are silence.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `deviation_hz` | `float` | *required* |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `fsk_modulate_nlevel(symbols: 'Any', sample_rate: 'float', samples_per_symbol: 'int', deviations_hz: 'Any', pad_symbols: 'int' = 0) -> 'np.ndarray'`

M-FSK (continuous phase): symbol index k -> frequency deviations_hz[k].
Inverse of fsk_demod_nlevel with thresholds=deviations_hz. 4-FSK as in
DMR/P25 is deviations_hz=(-3d, -d, d, 3d).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `deviations_hz` | `Any` | *required* |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `gaussian_taps(sps: 'int', bt: 'float' = 0.5, span_symbols: 'int' = 4) -> 'np.ndarray'`

Gaussian pulse-shaping filter for GFSK/GMSK, unit DC gain.

bt: the 3 dB bandwidth times the symbol period (GSM 0.3, Bluetooth 0.5).
The taps sum to 1, so a long run of equal bits reaches the full
deviation. Odd length, centred.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `sps` | `int` | *required* |
| `bt` | `float` | `0.5` |
| `span_symbols` | `int` | `4` |


**Returns:** `np.ndarray`



### `gfsk_modulate(bits: 'Any', sample_rate: 'float', samples_per_symbol: 'int', deviation_hz: 'float', bt: 'float' = 0.5, span_symbols: 'int' = 4, pad_symbols: 'int' = 0) -> 'np.ndarray'`

Gaussian FSK: the +/-1 bit stream is smoothed by a Gaussian pulse
before frequency modulation, which narrows the spectrum (Bluetooth:
BT 0.5, h 0.32; many ISM sensors and pagers similar). Bit 1 -> +dev.
bt: bandwidth-time product of the Gaussian (smaller = narrower spectrum,
more ISI). fsk_demod demodulates it (use channel_bw_hz and
smooth_samples, as for FSK).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `deviation_hz` | `float` | *required* |
| `bt` | `float` | `0.5` |
| `span_symbols` | `int` | `4` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `hamming74_decode(bits: 'Any') -> 'FECResult'`

Decode Hamming(7,4) blocks, correcting one error per block. Two or
more errors in a block are miscorrected (as with any Hamming code).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |


**Returns:** `FECResult`



### `hamming74_encode(bits: 'Any') -> 'np.ndarray'`

Hamming(7,4): each 4 data bits -> 7 bits (data then 3 parity),
correcting any single bit error per block. len(bits) must be a multiple
of 4.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |


**Returns:** `np.ndarray`



### `iir_apply(iq: 'Any', sos: 'Any') -> 'np.ndarray'`

Apply an IIR (second-order sections) causally. Starts from rest.

The recursion is scipy's ``sosfilt``: a per-sample feedback loop is the
one filtering operation that numpy cannot vectorize, and a Python loop
would be ~1000x slower. ``StreamingIIR`` carries the same filter's state
across blocks. Complex IQ is filtered as a whole (real coefficients).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sos` | `Any` | *required* |


**Returns:** `np.ndarray`



### `iir_apply_zero_phase(iq: 'Any', sos: 'Any') -> 'np.ndarray'`

Apply an IIR forward and backward: zero phase, squared magnitude.

The phase distortion of the forward pass is undone by the backward
pass, so nothing is delayed or smeared in time, and the magnitude
response is applied twice (a -3 dB cutoff becomes -6 dB, stopband
attenuation doubles in dB). Needs the whole record: for analysis, not
for streaming.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sos` | `Any` | *required* |


**Returns:** `np.ndarray`



### `instantaneous_frequency(iq: 'Any', sample_rate: 'float | None' = None) -> 'np.ndarray'`

The instantaneous frequency of a complex signal. OUR code.

Computed by the phase discriminator: the phase change between consecutive
samples, angle(x[n] * conj(x[n-1])). This is THE primitive under FM and FSK
demodulation, exposed so both build on it (and so you can analyze frequency
directly -- Doppler, drift, chirps).

Returns radians/sample, or Hz if sample_rate is given. Output length is
len(iq) - 1 (one difference per adjacent pair).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float | None` | `None` |


**Returns:** `np.ndarray`



### `instantaneous_phase(iq: 'Any', unwrap: 'bool' = True) -> 'np.ndarray'`

The phase angle of each complex sample. OUR code.

Returns the per-sample phase in radians. With unwrap=True the 2*pi jumps are
removed so the phase is continuous (useful for seeing accumulated phase /
measuring frequency as its slope).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `unwrap` | `bool` | `True` |


**Returns:** `np.ndarray`



### `interpolate(iq: 'Any', factor: 'int', half_len: 'int' = 10, compensate_delay: 'bool' = True) -> 'np.ndarray'`

Upsample by ``factor`` with interpolation filtering. OUR code.

Delay: compensated by default -- output sample m * factor is input
sample m. With compensate_delay=False the output is the causal filter's,
later by half_len input samples (see resample_poly).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `factor` | `int` | *required* |
| `half_len` | `int` | `10` |
| `compensate_delay` | `bool` | `True` |


**Returns:** `np.ndarray`



### `lfsr_sequence(length: 'int', taps: 'Any' = (7, 4), seed: 'Any' = None) -> 'np.ndarray'`

Maximal-length (PN) bit sequence from a Fibonacci LFSR.

taps: the polynomial's exponents, e.g. (7, 4) for x^7 + x^4 + 1 (the
802.11 scrambler, period 127). seed: the m register bits, most recent
first (default all ones). Each output bit is the XOR of the register
bits at the tap delays, and is shifted in.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `length` | `int` | *required* |
| `taps` | `Any` | `(7, 4)` |
| `seed` | `Any` | `None` |


**Returns:** `np.ndarray`



### `lms_equalize(symbols: 'Any', training: 'Any | None' = None, num_taps: 'int' = 11, mu: 'float' = 0.05, constellation: 'Any' = 'qpsk') -> 'EqualizerResult'`

Normalized-LMS decision-feedback-free linear equalizer. OUR code.

training: known transmitted symbols for the START of the stream (in the
    constellation's unit-power scale). The equalizer adapts toward them,
    then toward its own nearest-point decisions. Without training it is
    decision-directed from the first symbol, which works only when the
    eye is already open.
num_taps: odd is natural (the centre tap is the reference); span at
    least the channel's delay spread in symbols, with room to spare.
mu:       normalized step, 0 < mu < 2; 0.01-0.1 trades tracking speed
    for residual noise.
constellation: "bpsk", "qpsk", "8psk", "16qam" (Gray conventions as in
    the demods), or an array of points.
The input is scaled to unit rms first; the output is in the
constellation's unit-power scale, ready for the demod (qam16_demod with
normalize=True rescales by rms anyway).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `training` | `Any | None` | `None` |
| `num_taps` | `int` | `11` |
| `mu` | `float` | `0.05` |
| `constellation` | `Any` | `'qpsk'` |


**Returns:** `EqualizerResult`



### `manchester_decode(bits: 'Any', convention: 'str' = 'ieee', offset: 'int | None' = None) -> 'ManchesterResult'`

Decode Manchester chips (``bits`` holds the chips, 2 per data bit).

offset: which chip starts a bit pair. None tries both and keeps the one
with fewer invalid pairs: a chip stream sampled from the air usually
does not start on a bit boundary, and only the right pairing has a
transition in every pair.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `convention` | `str` | `'ieee'` |
| `offset` | `int | None` | `None` |


**Returns:** `ManchesterResult`



### `manchester_encode(bits: 'Any', convention: 'str' = 'ieee') -> 'np.ndarray'`

Two chips per bit. convention "ieee" (802.3): 0 -> 1,0 and 1 -> 0,1
(a rising mid-bit edge is a 1). "thomas" (G. E. Thomas): the opposite.
Returns uint8 chips, twice as many as bits.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `convention` | `str` | `'ieee'` |


**Returns:** `np.ndarray`



### `matched_filter(signal: 'Any', template: 'Any') -> 'np.ndarray'`

Correlate a known template against a signal. OUR code.

Returns the correlation magnitude; its peak marks where the template best
aligns with the signal.

NOTE: np.correlate already conjugates its second argument for complex
input, so the template is passed directly -- conjugating it ourselves would
double-conjugate and destroy the match. (Matched filtering for complex
baseband is correlation with the conjugated template, which is exactly what
np.correlate computes.)


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `signal` | `Any` | *required* |
| `template` | `Any` | *required* |


**Returns:** `np.ndarray`



### `msk_modulate(bits: 'Any', sample_rate: 'float', samples_per_symbol: 'int', pad_symbols: 'int' = 0) -> 'np.ndarray'`

Minimum-shift keying: continuous-phase FSK with modulation index 0.5
(deviation = symbol_rate / 4), the narrowest orthogonal FSK, and
constant envelope. Equivalent to fsk_modulate with deviation_hz =
sample_rate / (4 * samples_per_symbol); GMSK is gfsk_modulate with that
deviation and bt=0.3 (GSM).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `nask_modulate(symbols: 'Any', samples_per_symbol: 'int', levels: 'Any' = (0.0, 0.3333333333333333, 0.6666666666666666, 1.0), pad_symbols: 'int' = 0) -> 'np.ndarray'`

M-ASK: symbol index k (0..M-1) -> amplitude levels[k]. Inverse of
nask_slice (pass the same levels). The default is 4 evenly spaced
levels from off to full scale.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `levels` | `Any` | `(0.0, 0.3333333333333333, 0.6666666666666666, 1.0)` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `nask_slice(envelope: 'Any', n_levels: 'int' = 4, levels: 'Any | None' = None) -> 'np.ndarray'`

Slice an amplitude envelope into N levels (M-ASK). OUR code.

Generalizes 2-level OOK to N amplitude levels (4-ASK, 8-ASK). Returns a
per-sample symbol index in 0..n_levels-1.

levels: explicit amplitude centers; when given, they define the level
count and n_levels is ignored. If None, the centers are the means of
n_levels clusters of the envelope (1-D k-means), so they follow the
real levels, uniform or not, and noise peaks do not stretch them.
Earlier versions spread them evenly from min to max.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `envelope` | `Any` | *required* |
| `n_levels` | `int` | `4` |
| `levels` | `Any | None` | `None` |


**Returns:** `np.ndarray`



### `normalize(iq: 'Any', mode: 'str' = 'peak', target: 'float' = 1.0) -> 'np.ndarray'`

Rescale a signal's amplitude. EXPLICIT -- you choose if and how.

The library never normalizes silently; call this when you want it.

mode:
  "peak" : scale so max|x| == target (headroom-friendly; good before WAV
           output or display).
  "rms"  : scale so the RMS amplitude == target (good before a demod or
           detector that assumes a consistent level across captures).
  "none" : return unchanged (so a pipeline can be parameterized).
target: the desired peak or RMS level.

Returns a new array (does not modify the input). A zero/empty signal is
returned unchanged (nothing sensible to scale to).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `mode` | `str` | `'peak'` |
| `target` | `float` | `1.0` |


**Returns:** `np.ndarray`



### `notch(iq: 'Any', sample_rate: 'float', freq_hz: 'float', bandwidth_hz: 'float') -> 'np.ndarray'`

Remove a narrow interferer (a spur, a carrier, a hum line). OUR code.

Complex IQ: removes ONLY freq_hz (negative frequencies are distinct in
IQ), by shifting it to 0 Hz, applying a DC blocker
``y[n] = g*(x[n] - x[n-1]) + r*y[n-1]`` and shifting back. A real-tap
notch would also cut the mirror frequency -freq_hz, which in IQ is a
different, possibly wanted, signal.
Real input: a standard second-order notch (both +/- freq_hz, as a real
signal's spectrum is symmetric).

bandwidth_hz: the -3 dB width of the notch. Narrower = less of the
neighbouring signal lost, but a longer settling time (~sample_rate /
(pi * bandwidth_hz) samples) and a slower response to a drifting spur.

Causal (starts from rest), so the first few time constants still hold
the interferer.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `freq_hz` | `float` | *required* |
| `bandwidth_hz` | `float` | *required* |


**Returns:** `np.ndarray`



### `occupied_bandwidth(iq: 'Any', sample_rate: 'float', fraction: 'float' = 0.99, nfft: 'int' = 1024) -> 'float'`

Bandwidth containing ``fraction`` of the total power (e.g. 99%). OUR code.

The standard occupied-bandwidth definition: from the averaged PSD, the
frequency interval between the point where the cumulative power (low to
high frequency) reaches (1 - fraction)/2 of the total and the point where
it reaches 1 - (1 - fraction)/2. It is computed WHEREVER the signal sits in
the span -- a tone at +100 kHz has the bandwidth of a tone, not of a
200 kHz band around DC. (An earlier version integrated outward from 0 Hz,
which assumed the signal was centred and reported 203 kHz for that tone,
and 1.47 MHz for a 200 kHz FM station tuned off centre.)

Returns the bandwidth in Hz, quantized to the PSD's bin spacing
(sample_rate / nfft). Raises ValueError for fraction outside (0, 1].


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `fraction` | `float` | `0.99` |
| `nfft` | `int` | `1024` |


**Returns:** `float`



### `ook_envelope(iq: 'Any') -> 'np.ndarray'`

On-off-keying / ASK front end: the magnitude envelope. OUR code.

Returns |iq| (no DC block -- OOK threshold detection wants the absolute
level). Feed to ``ook_slice`` to recover bits.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |


**Returns:** `np.ndarray`



### `ook_modulate(bits: 'Any', samples_per_symbol: 'int', high: 'float' = 1.0, low: 'float' = 0.0, pad_symbols: 'int' = 0) -> 'np.ndarray'`

On-off keying: bit 1 -> carrier on, bit 0 -> off. Inverse of ook_slice.

The simplest digital modulation. Each bit becomes samples_per_symbol samples
at amplitude `high` (for 1) or `low` (for 0). ook_envelope + ook_slice
recover the bits by thresholding the magnitude.

bits:               sequence of 0/1.
samples_per_symbol: samples per bit.
pad_symbols:        symbols of silence appended to EACH end of the burst
                    (default 0: exact legacy output). The first/last
                    symbols of an unpadded burst sit flush against the
                    buffer edges, where instantaneous-frequency and filter
                    edge effects corrupt them -- a loopback at zero delay
                    hides this; any real capture (arbitrary delay, burst
                    embedded in noise) exposes it. Use >= 4 for anything
                    leaving a same-buffer loopback.

Returns complex64 baseband (real-valued amplitude, zero phase).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `high` | `float` | `1.0` |
| `low` | `float` | `0.0` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `ook_slice(envelope: 'Any', threshold: 'float | None' = None) -> 'np.ndarray'`

Threshold an OOK envelope into a 0/1 stream. OUR code.

threshold: level above which a sample is '1'. If None, the midpoint
between the means of the 'off' and 'on' clusters (2-level k-means on
the envelope). Earlier versions used the midpoint of the envelope's min
and max, which noise peaks drag upward: 4-6 dB worse than theory.
The automatic threshold assumes both levels occur in the input; on a
record that is all 'off' (noise only) it splits the noise in two, so
gate with find_bursts first, or pass threshold. Returns a uint8 array
of 0/1.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `envelope` | `Any` | *required* |
| `threshold` | `float | None` | `None` |


**Returns:** `np.ndarray`



### `pll(iq: 'Any', sample_rate: 'float', loop_bw: 'float' = 0.01, damping: 'float' = 0.707, initial_hz: 'float' = 0.0) -> 'PLLResult'`

Second-order phase-locked loop on a tone or residual carrier. OUR code.

Locks an NCO to the strongest tone near ``initial_hz`` and follows it:
an AM carrier, the FM stereo pilot (after filtering to it), a CW beacon,
a reference tone for clock measurement. The phase detector is the exact
angle of ``x * exp(-j*phase)``, so it works for any amplitude. For
modulated signals use carrier_recovery (its detectors ignore the data);
this loop expects an unmodulated carrier.

loop_bw, damping: as carrier_recovery (normalized to the sample rate).
Pull-in is about +/- 2*loop_bw*sample_rate around initial_hz; for a tone
further away start from estimate_cfo. Per-sample Python loop: ~1 s per
million samples.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `loop_bw` | `float` | `0.01` |
| `damping` | `float` | `0.707` |
| `initial_hz` | `float` | `0.0` |


**Returns:** `PLLResult`



### `power_dbfs(iq: 'Any') -> 'float'`

Mean power of a complex signal in dBFS (dB relative to |amp|=1).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |


**Returns:** `float`



### `power_dbm(iq: 'Any', cal_offset_db: 'float') -> 'float'`

Absolute power in dBm = power_dbfs(iq) + cal_offset_db. OUR code.

The one-off, stateless form: you supply the calibration offset directly.
For repeated work, or to keep the offset with the conditions it's valid for,
use a `Calibration` object instead.

The result is only meaningful if cal_offset_db came from a real measurement
of a known reference at the SAME gain/frequency as `iq`. Garbage offset in,
confidently-wrong dBm out -- there is no way for this function to check that,
so the responsibility is yours.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `cal_offset_db` | `float` | *required* |


**Returns:** `float`



### `psd(iq: 'Any', sample_rate: 'float', nfft: 'int' = 1024, window: 'str | np.ndarray | None' = 'hann', center_freq: 'float' = 0.0, scaling: 'str' = 'density', average: 'str' = 'mean') -> 'tuple[np.ndarray, np.ndarray]'`

Power spectral density of a complex signal via Welch averaging. OUR code.

Splits the signal into nfft-length frames, windows each, FFTs (numpy),
accumulates |X|^2, averages, and scales. Returns (freqs_hz, psd_db).

scaling:   "density" (default) -> dB relative to 1 (unit^2)/Hz: the
           averaged |FFT|^2 divided by sample_rate * sum(window^2). The
           level of a tone then depends on nfft and sample_rate (it is a
           density), which is right for comparing noise floors and for
           integrating power over a band.
           "dbfs" -> dB relative to full scale PER BIN: divided by
           sum(window)^2, so a full-scale complex tone (|x| = 1, the level
           a HackRF/RTL-SDR int8 sample of +/-127 lands on after /128)
           sitting on a bin reads 0 dBFS, independent of nfft and
           sample_rate. This is what a spectrum display wants. A tone
           between bins reads lower by the window's scalloping loss (up to
           1.4 dB for Hann).
average:   how the frames combine. "mean" (default): Welch, the
           estimate of the power spectrum. "max": peak hold, the
           highest level each bin reached in any frame (catches bursts
           and hoppers that a mean dilutes). "min": the quietest frame
           per bin (the noise floor under intermittent signals).
           "median": robust to a few loud frames. Only "mean" is an
           unbiased power estimate; max and min of noise sit above and
           below the true density by an amount that grows with the
           number of frames.
freqs_hz:  frequency axis centered on center_freq, fftshifted (low->high).
psd_db:    10*log10 of the averaged, scaled power spectrum.

Raises ValueError if the signal is shorter than one frame (len(iq) < nfft):
there is no full frame to transform. Pass a smaller nfft, or pad the signal
yourself if that is what you mean. (An earlier version silently returned a
flat -200 dB floor here, which made every downstream measurement --
occupied_bandwidth, snr_db -- confidently wrong on short inputs.)


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `nfft` | `int` | `1024` |
| `window` | `str | np.ndarray | None` | `'hann'` |
| `center_freq` | `float` | `0.0` |
| `scaling` | `str` | `'density'` |
| `average` | `str` | `'mean'` |


**Returns:** `tuple[np.ndarray, np.ndarray]`



### `psk8_demod(symbols: 'Any') -> 'DemodResult'`

Demodulate 8-PSK from recovered symbols. OUR code.

8-PSK carries 3 bits/symbol in eight phase points (45-degree spacing).
COHERENT: assumes carrier-aligned, symbol-timed input (recover first, as in
qpsk_demod). Higher-order PSK demands more SNR -- the eight points are
closer together -- so on an 8-bit SDR like the HackRF this needs a strong,
clean signal. Returns (bits, sector) where bits is uint8 (3 per symbol) and
sector is the chosen 0..7 phase sector.

Honest note: at 45-degree spacing, a small residual carrier error rotates
points across decision boundaries, so good carrier recovery matters more
here than for QPSK.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |


**Returns:** `DemodResult`



### `psk8_modulate(bits: 'Any', samples_per_symbol: 'int' = 1, pulse_shaping: 'bool' = False, beta: 'float' = 0.35, span_symbols: 'int' = 8, pad_symbols: 'int' = 0) -> 'np.ndarray'`

8-PSK: 3 Gray-coded bits per symbol, sector k at phase k*45 degrees.
Inverse of psk8_demod. len(bits) must be a multiple of 3.
Returns complex64, unit magnitude symbols.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | `1` |
| `pulse_shaping` | `bool` | `False` |
| `beta` | `float` | `0.35` |
| `span_symbols` | `int` | `8` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `pulse_shape(symbols: 'Any', sps: 'int', span_symbols: 'int' = 8, beta: 'float' = 0.35) -> 'np.ndarray'`

Upsample symbols and shape them with an RRC pulse. OUR code.

The standard transmit-side digital chain: take complex symbols (e.g. PSK
constellation points), upsample by sps, and convolve with a root-raised-cosine
pulse so the result is bandlimited and ISI-free when matched-filtered on
receive. Returns the shaped complex64 baseband signal.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `sps` | `int` | *required* |
| `span_symbols` | `int` | `8` |
| `beta` | `float` | `0.35` |


**Returns:** `np.ndarray`



### `qam16_demod(symbols: 'Any', normalize: 'bool' = True) -> 'DemodResult'`

Demodulate QAM-16 from recovered symbols. OUR code.

COHERENT and amplitude-sensitive: assumes carrier-aligned, symbol-timed
input AND a known amplitude scale (QAM decisions depend on absolute level,
unlike PSK). Recover first, then normalize:

    corr = carrier_recovery(iq, method="costas", order=4)
    syms = symbol_sync(corr, sps)
    bits, pts = qam16_demod(syms)   # normalize=True scales by RMS

The 16 points sit on a 4x4 grid at I,Q in {-3,-1,+1,+3} (scaled). Each axis
carries 2 Gray-coded bits. Returns (bits, points) -- 4 bits/symbol and the
chosen grid points (for plotting the constellation).

normalize=True scales the input so its RMS matches the standard grid; this
is the one place QAM needs an amplitude assumption, and it's explicit. Pass
normalize=False if you've already scaled the signal yourself.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `normalize` | `bool` | `True` |


**Returns:** `DemodResult`



### `qam16_modulate(bits: 'Any', samples_per_symbol: 'int' = 1, pulse_shaping: 'bool' = False, beta: 'float' = 0.35, span_symbols: 'int' = 8, pad_symbols: 'int' = 0) -> 'np.ndarray'`

16-QAM: 4 bits per symbol, 2 Gray-coded bits per axis (I first) on
levels {-3, -1, +1, +3}, scaled to unit average power (/sqrt(10)).
Inverse of qam16_demod. len(bits) must be a multiple of 4.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | `1` |
| `pulse_shaping` | `bool` | `False` |
| `beta` | `float` | `0.35` |
| `span_symbols` | `int` | `8` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `qpsk_demod(symbols: 'Any', gray: 'bool' = True) -> 'DemodResult'`

Demodulate QPSK from recovered symbols. OUR code.

QPSK carries 2 bits/symbol in four phase points (the four quadrants of the
complex plane). This is a COHERENT demod: it assumes the symbols are already
carrier-aligned and symbol-timed. For a raw capture, recover first:

    from sdr_dsp.core import carrier_recovery, symbol_sync
    corr = carrier_recovery(iq, method="costas", order=4)
    syms = symbol_sync(corr, sps)
    bits, _ = qpsk_demod(syms)

The library does NOT auto-recover -- you compose the recovery you want, so
nothing is hidden. Returns (bits, decisions) where bits is uint8 (2 per
symbol) and decisions are the constellation points chosen (for plotting).

gray=True uses Gray coding (adjacent quadrants differ by one bit), the
standard choice that minimizes bit errors.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `gray` | `bool` | `True` |


**Returns:** `DemodResult`



### `qpsk_modulate(bits: 'Any', samples_per_symbol: 'int' = 1, pulse_shaping: 'bool' = False, beta: 'float' = 0.35, span_symbols: 'int' = 8, gray: 'bool' = True, pad_symbols: 'int' = 0) -> 'np.ndarray'`

QPSK: 2 bits per symbol, Gray-coded quadrants. Inverse of qpsk_demod.

Pairs of bits map to the four points (1+1j, -1+1j, -1-1j, 1-1j)/sqrt(2) via
the same Gray convention qpsk_demod uses, so the round-trip is exact. The
bit count must be even (QPSK consumes bits in pairs); an odd count is a
ValueError rather than a silently dropped bit.

bits:               sequence of 0/1 (length must be even).
samples_per_symbol: samples per symbol.
pulse_shaping:      RRC-shape the symbols if True.
gray:               use Gray coding (match the demod).

Returns complex64 baseband.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | `1` |
| `pulse_shaping` | `bool` | `False` |
| `beta` | `float` | `0.35` |
| `span_symbols` | `int` | `8` |
| `gray` | `bool` | `True` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `remove_dc(iq: 'Any') -> 'np.ndarray'`

Remove the DC offset / LO leakage: subtract the complex mean. OUR code.

Direct-conversion SDRs leak their local oscillator into the band center,
producing a spurious spike at 0 Hz that isn't a real signal. Subtracting the
mean removes it. Returns complex64.

CAVEAT: the whole-record mean is only the DC offset when the record is
mostly noise. If a strong burst dominates the record (a triggered packet
capture), the burst's own mean contaminates the estimate and subtracting
it bends the signal. In that case estimate DC from a signal-free segment
and subtract that -- or better, capture offset-tuned (tune the hardware
100-200 kHz off-target and tune_to_baseband in software) so the LO spike
is never near your signal in the first place. See docs/DC_SPIKE.md.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |


**Returns:** `np.ndarray`



### `resample_fractional(iq: 'Any', ratio: 'float', antialias: 'bool' = True) -> 'np.ndarray'`

Resample by any real ratio (out rate = ratio * in rate). OUR code.

A cubic Lagrange (Farrow) interpolator evaluates the signal at
t_k = k / ratio input samples, so the ratio need not be rational with
small terms: 2.4 Msps -> 2.048 Msps is ratio 0.85333..., which
resample_poly would only manage as 128/150 with a 6,000-tap filter.

antialias: for ratio < 1, lowpass to 0.45 * ratio of the input rate
    first (a cubic interpolator alone rejects little, so a decimating
    call would alias). Turn off if the signal is already band-limited.
The cubic interpolator itself is accurate to ~-50 dB for content below
~1/8 of the sample rate and droops toward Nyquist: oversample the
input (resample_poly up by 2-4 first) when content reaches Nyquist.
Output sample 0 is input time 0.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `ratio` | `float` | *required* |
| `antialias` | `bool` | `True` |


**Returns:** `np.ndarray`



### `resample_poly(iq: 'Any', up: 'int', down: 'int', half_len: 'int' = 10, window: 'str' = 'hamming', compensate_delay: 'bool' = True) -> 'np.ndarray'`

Rational resample by up/down. OUR implementation (polyphase).

A rational resample is: insert (up-1) zeros between samples, lowpass at the
upsampled rate, keep every down-th sample. Doing it literally filters
``up`` times more samples than it keeps and multiplies mostly by zeros
(``_resample_poly_direct`` -- 300x slower than this at 24/125). The
polyphase form computes only the outputs that survive: every output sample
sits at one of ``up`` phases of the zero-stuffed grid, and at phase p only
the taps h[p], h[p+up], h[p+2*up], ... ever meet a non-zero input, so each
phase is an ordinary convolution of the INPUT with that short sub-filter,
evaluated at a stride of ``down``. The result is the same filter and the
same samples as the direct form (tested to 1e-12), at ``1/up`` of the work.

The anti-alias filter is designed by scipy (firwin, our implementation
rule); its group delay is compensated so output aligns with input, and the
output length is ceil(n * up / down), both matching
``scipy.signal.resample_poly`` (verified in tests).

up, down:  resampling ratio, as positive INTEGERS (reduced internally).
           A non-integer is an error, not rounded: resample_poly(x, 2.7, 1)
           once silently became a 2x resample. For an arbitrary ratio pick
           an integer pair (e.g. 27/10) or use decimate()/interpolate().
half_len:  controls filter length / quality.
compensate_delay: True (default) removes the anti-alias filter's group
           delay, so output sample m lines up with input time
           m * down / up. False gives the causal filter's output instead,
           as a real-time filter would produce it: the same samples, later
           by half_len * max(up, down) / up INPUT samples (for decimate by
           D that is half_len * D input samples, i.e. half_len output
           samples). The output length is the same either way, so with
           False the last part of the signal falls off the end.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `up` | `int` | *required* |
| `down` | `int` | *required* |
| `half_len` | `int` | `10` |
| `window` | `str` | `'hamming'` |
| `compensate_delay` | `bool` | `True` |


**Returns:** `np.ndarray`



### `rrc_taps(sps: 'int', span_symbols: 'int' = 8, beta: 'float' = 0.35) -> 'np.ndarray'`

Root-raised-cosine filter taps. OUR code.

sps:          samples per symbol (the upsampling factor).
span_symbols: how many symbols wide the pulse is (longer = sharper spectrum).
beta:         roll-off factor in [0, 1]; larger = more bandwidth, gentler.

Returns the normalized tap array. Used on BOTH ends: shape on transmit,
matched-filter with the same taps on receive (root * root = raised cosine,
the zero-ISI pulse).

The tap count is always odd, so there is a tap at t = 0 and shaped symbols
land on the sampling grid: sps * span_symbols + 1 taps, or one more when
sps * span_symbols is odd.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `sps` | `int` | *required* |
| `span_symbols` | `int` | `8` |
| `beta` | `float` | `0.35` |


**Returns:** `np.ndarray`



### `sample_symbols(bits: 'Any', samples_per_symbol: 'int', active: 'Any | None' = None) -> 'np.ndarray'`

Decimate an over-sampled 0/1 stream to symbols at the RIGHT phase. OUR code.

A per-sample bit stream (from fsk_demod / ook_slice) carries each symbol
samples_per_symbol times, but a real capture arrives with an arbitrary
delay -- so a fixed stride like bits[sps//2::sps] samples at an arbitrary
point in each symbol, sometimes right on the transitions. This estimates
the symbol phase FROM the stream itself: transitions can only occur at
symbol boundaries, so the circular mean of (transition_index mod sps) is
the boundary phase, and boundary + sps/2 is the symbol center.

Contrast with slice_to_symbols, which is run-length based: robust to
unknown phase but a single glitch sample inserts/deletes a bit and shifts
everything after it. This keeps the fixed-stride robustness (a glitch
corrupts one bit, not the alignment) while removing the phase assumption.
Use this one on hardware captures.

bits:               per-sample 0/1 stream (uint8).
samples_per_symbol: the (integer) oversampling factor.
active:             optional boolean mask, same length as bits (or 1 less,
                    e.g. from a len-1 instantaneous-frequency chain).
                    Transitions outside the mask are ignored when
                    estimating the phase -- pass envelope > threshold so
                    garbage flicker in silence between bursts doesn't
                    pollute the estimate.

Returns a uint8 array with one entry per symbol period.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `active` | `Any | None` | `None` |


**Returns:** `np.ndarray`



### `scramble(bits: 'Any', taps: 'Any' = (7, 4), seed: 'Any' = None) -> 'np.ndarray'`

Multiplicative (self-synchronizing) scrambler:
y[n] = x[n] XOR y[n - d1] XOR y[n - d2] ... The receiver's
``descramble`` needs no alignment: after m correct bits it is in step.
A channel bit error is multiplied (one error becomes 1 + len(taps)).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `taps` | `Any` | `(7, 4)` |
| `seed` | `Any` | `None` |


**Returns:** `np.ndarray`



### `slice_to_symbols(bits: 'Any', samples_per_symbol: 'float') -> 'np.ndarray'`

Collapse an over-sampled 0/1 stream into one bit per symbol. OUR code.

Given the samples-per-symbol, walk each run and emit its value repeated
round(run_length / spb) times. Returns a uint8 array of symbol bits.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `float` | *required* |


**Returns:** `np.ndarray`



### `snr_db(iq: 'Any', sample_rate: 'float', signal_band_hz: 'Any', nfft: 'int' = 1024) -> 'float'`

Estimate SNR by comparing in-band power to out-of-band (noise) power.

signal_band_hz: (low, high) frequency range (relative to center) holding
                the signal. Everything else in the spectrum is treated as
                noise, assumed white.

The result uses the same definition as ``add_noise``: total signal power
over total noise power across the whole sampled bandwidth. The noise
density is measured out of band; the signal power is the in-band power
less the noise lying under it. So ``snr_db(add_noise(x, s), ...)`` reads
about ``s`` when signal_band_hz covers the signal. Returns ``-inf`` when
the band holds no power above the noise floor. A coarse but useful
estimate: it is only as good as the white-noise assumption and the band
you give it.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `signal_band_hz` | `Any` | *required* |
| `nfft` | `int` | `1024` |


**Returns:** `float`



### `spectrogram(iq: 'Any', sample_rate: 'float', nfft: 'int' = 1024, overlap: 'float' = 0.5, window: 'str | np.ndarray | None' = 'hann', center_freq: 'float' = 0.0) -> 'tuple[np.ndarray, np.ndarray, np.ndarray]'`

Time-frequency spectrogram. OUR code (numpy FFT per frame).

Returns (freqs_hz, times_s, sxx_db) where sxx_db has shape
(n_frames, nfft): one spectrum row per hop.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `nfft` | `int` | `1024` |
| `overlap` | `float` | `0.5` |
| `window` | `str | np.ndarray | None` | `'hann'` |
| `center_freq` | `float` | `0.0` |


**Returns:** `tuple[np.ndarray, np.ndarray, np.ndarray]`



### `squelch(iq: 'Any', threshold_dbfs: 'float', time_constant: 'int' = 256, hysteresis_db: 'float' = 3.0, hang: 'int' = 0) -> 'SquelchResult'`

Gate a signal on its smoothed power. OUR code.

threshold_dbfs: open when the smoothed power rises above this (dBFS:
                a full-scale complex sinusoid, |x| = 1, is 0 dBFS).
time_constant:  samples of the one-pole power smoother. Longer = steadier
                decision on noisy power, slower to open (a squelch on
                FM audio usually wants ~10-50 ms).
hysteresis_db:  close only when the power falls this far BELOW the
                threshold, so a signal hovering at the threshold does
                not chatter open and shut.
hang:           samples to stay open after the power drops (bridges
                gaps between syllables or packets).
Whole-record and causal: the decision at sample n uses samples <= n.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `threshold_dbfs` | `float` | *required* |
| `time_constant` | `int` | `256` |
| `hysteresis_db` | `float` | `3.0` |
| `hang` | `int` | `0` |


**Returns:** `SquelchResult`



### `ssb_demod(iq: 'Any', sample_rate: 'float', sideband: 'str' = 'usb', bfo_hz: 'float' = 0.0) -> 'np.ndarray'`

Demodulate single-sideband (USB or LSB). OUR code.

SSB transmits one sideband of an AM signal with the carrier suppressed. In a
complex baseband capture the two sidebands are ALREADY separated: positive
frequencies are the upper sideband, negative frequencies the lower. So we
select a sideband by keeping only positive (USB) or only negative (LSB)
frequency content, then take the real part as audio.

(Note: simply conjugating and taking the real part does NOT work --
real(z) == real(conj(z)) -- so sideband selection must happen in the
frequency domain, which is what we do here.)

bfo_hz applies a beat-frequency-oscillator shift to fine-tune pitch, as a
real radio's BFO does (user-controlled).

Returns the real demodulated audio.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `sideband` | `str` | `'usb'` |
| `bfo_hz` | `float` | `0.0` |


**Returns:** `np.ndarray`



### `ssb_modulate(message: 'Any', sideband: 'str' = 'usb') -> 'np.ndarray'`

SSB-modulate a real message into IQ. Inverse of ssb_demod. OUR code.

Single-sideband keeps one sideband of the message's analytic signal and
suppresses the carrier and the other sideband. We build the analytic signal
(positive frequencies only) for USB; conjugate for LSB. ssb_demod recovers
the real message by selecting the matching sideband.

message:  real message.
sideband: "usb" (upper) or "lsb" (lower).

Returns complex64 IQ -- the single-sideband analytic signal.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `message` | `Any` | *required* |
| `sideband` | `str` | `'usb'` |


**Returns:** `np.ndarray`



### `symbol_sync(iq: 'Any', samples_per_symbol: 'float', method: 'str' = 'gardner', loop_bw: 'float' = 0.01, damping: 'float' = 0.707, diagnostics: 'bool' = False, csv_path: 'str | os.PathLike[str] | None' = None, lock_threshold: 'float | None' = None) -> 'np.ndarray | tuple[np.ndarray, LoopDiagnostics]'`

Recover symbol timing: pick the best sampling instant per symbol. OUR code.

Returns the symbol-spaced samples (one complex value per recovered symbol).
With diagnostics=True, returns (symbols, LoopDiagnostics) where the error is
the timing-error-detector output in samples and the estimate is the
fractional sampling offset (tau modulo the nominal sps; it drifts when the
loop is tracking a symbol-rate error, which is the loop doing its job).
`lock` / `locked` mean the loop has SETTLED: the rms timing correction it
applies per symbol, over a 20-symbol window, is below lock_threshold
samples (default sps/16 -- 0.5 sample at 8 sps, which the loop meets at
5 dB SNR while still decoding BPSK without error). Lock does not mean a
signal is present: a narrow loop on pure noise settles too. Establish
presence separately (capture_health, power detection).

method:
  "gardner"        : Gardner TED -- carrier-independent, needs ~2 sps.
  "early_late"     : early-late gate -- simple, intuitive.
  "mueller_muller" : Mueller & Muller -- 1 sps, decision-aided.
samples_per_symbol: nominal sps (from estimate_symbol_rate or known rate).
loop_bw, damping: normalized loop bandwidth (fraction of the symbol rate)
  and damping ratio of the second-order loop filter -- the same
  parametrization as carrier_recovery, so 0.01 means the same thing in
  both. The loop filter has a proportional path (phase) and an integral
  path (symbol-rate error), so a steady sps mismatch is tracked out, not
  carried as a standing error.

How the TED output is conditioned before it drives the loop:
  * normalized by the signal's mean power -- every TED here scales with
    |x|^2, so without this a strong input would overshoot and skip symbols;
  * scaled by the TED's nominal S-curve slope (TED_GAIN below, measured on
    RRC beta=0.35 pulses after a matched filter), so the error is in units
    of SAMPLES of timing offset and loop_bw is comparable across methods;
  * each correction clamped to +/- sps/4.

Measured pull-in -- the symbol-rate error acquired within a 400-symbol
burst in 10 of 10 random bit patterns (clean RRC BPSK, matched-filtered),
pinned by tests/test_sync.py:
                    loop_bw 0.01   0.02    0.05
    gardner           +/-0.5%    1.0%    2.0%
    mueller_muller    +/-0.5%    1.5%    3.0%
    early_late        +/-0.25%   0.5%    unstable -- keep it <= 0.02
Larger errors are acquired on SOME patterns (Gardner takes 1% at 0.01
about one burst in five); for a dependable lock either widen the loop or
hand it a better sps from estimate_symbol_rate. In 5 dB noise all three
lock on most bursts and cycle-slip on roughly one in ten.

Cost in AWGN, Gardner at 4 sps on RRC QPSK/BPSK (tests/test_ber_theory.py
pins the chain within 1 dB of theory): the loop's timing jitter costs
~0.2 dB of Eb/N0 against ideal sampling at loop_bw 0.01, ~0.05 dB at
0.002. Over 200k symbols, BPSK at 3 dB Eb/N0 slipped a symbol 4 times at
loop_bw 0.01 and never at 0.005; at 5 dB, and for QPSK at 3 dB, none.
So: a wide loop to acquire, a narrow one for long low-SNR streams.
early_late is the classic early-late gate; on random data its +/-T/4 taps
see uncancelled ISI from neighbouring symbols (high "self-noise"), so it
tracks the least and should be read as the teaching baseline. Gardner is
carrier-phase-independent (use it before carrier recovery); Mueller &
Muller is decision-directed (use it after, or on a clean constellation).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `samples_per_symbol` | `float` | *required* |
| `method` | `str` | `'gardner'` |
| `loop_bw` | `float` | `0.01` |
| `damping` | `float` | `0.707` |
| `diagnostics` | `bool` | `False` |
| `csv_path` | `str | os.PathLike[str] | None` | `None` |
| `lock_threshold` | `float | None` | `None` |


**Returns:** `np.ndarray | tuple[np.ndarray, LoopDiagnostics]`



### `to_db(x: 'Any', *, power: 'bool' = True, epsilon: 'float' = 1e-20) -> 'np.ndarray'`

Convert linear values to dB.

power=True  : x is a power quantity      -> 10*log10(x)
power=False : x is an amplitude/voltage  -> 20*log10(x)
epsilon floors the input so zeros don't produce -inf.
Negative and complex values are taken by magnitude (|x|): pass an FFT
bin or a complex sample straight in. (Until 2026-12-24 a complex input
was cast to float first, which silently dropped its imaginary part:
to_db(0.5j) read -200 dB.)


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `x` | `Any` | *required* |
| `power` | `bool` | `True` |
| `epsilon` | `float` | `1e-20` |


**Returns:** `np.ndarray`



### `tune_to_baseband(iq: 'Any', sample_rate: 'float', offset_hz: 'float') -> 'np.ndarray'`

Bring a signal sitting at +offset_hz down to 0 Hz (DC).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `offset_hz` | `float` | *required* |


**Returns:** `np.ndarray`



### `upsample(symbols: 'Any', sps: 'int') -> 'np.ndarray'`

Insert sps-1 zeros between symbols (zero-stuffing). OUR code.

The first step of pulse shaping: place each symbol on the output grid, then
filter to spread it into a pulse. Returns a complex64 array sps times longer.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `sps` | `int` | *required* |


**Returns:** `np.ndarray`



### `viterbi_decode(symbols: 'Any', polys: 'Any' = (121, 91), constraint_length: 'int' = 7, terminated: 'bool' = True) -> 'FECResult'`

Maximum-likelihood decoding of ``conv_encode``'s output.

symbols: hard bits (uint8/bool 0/1) or soft values (float: > 0 means a 1
is more likely, larger = surer -- e.g. bpsk_demod's soft output, or
received BPSK amplitudes). Soft decisions are worth ~2 dB over hard.
terminated: the encoder appended K-1 zero bits (they are removed).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `polys` | `Any` | `(121, 91)` |
| `constraint_length` | `int` | `7` |
| `terminated` | `bool` | `True` |


**Returns:** `FECResult`



### `whiten(bits: 'Any', taps: 'Any' = (7, 4), seed: 'Any' = None) -> 'np.ndarray'`

Additive scrambling: bits XOR lfsr_sequence. Applying it twice with
the same taps and seed restores the bits. Both ends must start the LFSR
at the same point (a frame boundary).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `taps` | `Any` | `(7, 4)` |
| `seed` | `Any` | `None` |


**Returns:** `np.ndarray`



---

## core — pure DSP

Every signal-processing primitive. numpy + scipy only.

Import: `import sdr_dsp.core`

### Classes

### class `AGC`

Streaming AGC: the agc() loop with memory across blocks.

A per-block AGC that reset each block would lurch at every boundary. This
holds the gain and level between blocks so the loop is continuous, and calls
the same agc() core -- it adds memory, not new DSP. Use it as a Pipeline
stage; the last gain trace is kept on `.last_gain` so a .tap() can watch it.

    stage = AGC(mode="rms", target=1.0, attack=0.01, decay=0.001)
    pipe.add(stage, "agc").tap(lambda b: meter.update(stage.last_gain))

Like the function, it never hides what it did: every processed block has its
gain trace available, and the same caveats apply (do calibration before AGC;
set max_gain to bound silent-gap runaway).


**Constructor:** `AGC(self, mode: 'str' = 'rms', target: 'float' = 1.0, attack: 'float' = 0.01, decay: 'float' = 0.001, max_gain: 'float | None' = None) -> None`

| Parameter | Type | Default |
|---|---|---|
| `mode` | `str` | `'rms'` |
| `target` | `float` | `1.0` |
| `attack` | `float` | `0.01` |
| `decay` | `float` | `0.001` |
| `max_gain` | `float | None` | `None` |


**Methods:**

#### `reset(self) -> 'None'`

Forget the carried state (start the next block fresh).



**Attributes:**

- `mode`: `str`
- `target`: `float`
- `attack`: `float`
- `decay`: `float`
- `max_gain`: `float | None`



### class `BERResult`

ber: errors / bits. errors, bits: the counts. shift: received-stream
offset that gave the best alignment (rx[shift + i] compared with tx[i]).
inverted: True when the best match was the complement (a 180-degree
phase ambiguity); errors then counts against the complement.


**Attributes:**

- `ber`: `ForwardRef('float')`
- `errors`: `ForwardRef('int')`
- `bits`: `ForwardRef('int')`
- `shift`: `ForwardRef('int')`
- `inverted`: `ForwardRef('bool')`



### class `Calibration`

A dBFS->dBm offset plus the conditions it was measured under.

The offset alone is a footgun -- it's only valid for the receive-chain setup
it was measured at. So a Calibration carries that context: `frequency_hz`
(first-class, for the drift warning) and a free-form `conditions` dict for
everything else (gains, antenna, SDR model, temperature -- whatever you want
to record). `notes` and `measured_at` are for your own bookkeeping.

Apply it with `.power_dbm(iq)`. If you apply it far from `frequency_hz`, it
warns (the offset drifts with frequency); pass `warn=False` to silence, or
widen/disable the threshold with `drift_warn_hz`.


**Constructor:** `Calibration(self, offset_db: 'float', frequency_hz: 'float | None' = None, conditions: 'dict[str, Any]' = <factory>, notes: 'str' = '', measured_at: 'str' = '', drift_warn_hz: 'float' = 5000000.0) -> None`

| Parameter | Type | Default |
|---|---|---|
| `offset_db` | `float` | *required* |
| `frequency_hz` | `float | None` | `None` |
| `conditions` | `dict[str, Any]` | `<factory>` |
| `notes` | `str` | `''` |
| `measured_at` | `str` | `''` |
| `drift_warn_hz` | `float` | `5000000.0` |


**Methods:**

#### `load(path: 'str | os.PathLike[str]') -> 'Calibration'`

Load a calibration saved by `save`.

| Parameter | Type | Default |
|---|---|---|
| `path` | `str | os.PathLike[str]` | *required* |


#### `power_dbm(self, iq: 'Any', at_frequency_hz: 'float | None' = None, warn: 'bool' = True) -> 'float'`

Absolute power of `iq` in dBm, using this calibration's offset.

at_frequency_hz: the frequency `iq` was captured at, if known. When both
    this and the calibration's frequency_hz are set, applying the
    calibration more than drift_warn_hz away raises a warning (the offset
    is only valid near where it was measured).
warn: set False to silence the drift warning for this call.

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `at_frequency_hz` | `float | None` | `None` |
| `warn` | `bool` | `True` |


#### `save(self, path: 'str | os.PathLike[str]') -> 'str'`

Write the calibration to a human-readable JSON file.

| Parameter | Type | Default |
|---|---|---|
| `path` | `str | os.PathLike[str]` | *required* |



**Attributes:**

- `offset_db`: `float`
- `frequency_hz`: `float | None`
- `conditions`: `dict[str, Any]`
- `notes`: `str`
- `measured_at`: `str`
- `drift_warn_hz`: `float`



### class `DemodResult`

Hard bits plus the soft information behind them.

bits: uint8 array of 0/1, k bits per symbol for a 2^k-ary scheme.
soft: per-symbol decision information; its meaning depends on the demod
      (bpsk/dbpsk: the real-axis statistic, float64; qpsk/qam16: the
      chosen constellation points, complex64; psk8: the sector index,
      uint8; dqpsk: the differential angle, float64). Confidence,
      constellation plots and EVM all start from here.


**Attributes:**

- `bits`: `ForwardRef('np.ndarray')`
- `soft`: `ForwardRef('np.ndarray')`



### class `DeviceImpairments`

A fixed bundle of impairments = one virtual device's signature.

Frozen and fully inspectable: the same instance applied to any signal
produces that "device's" fingerprint, and the fields *are* the ground truth
the estimators are tested against.


**Constructor:** `DeviceImpairments(self, iq_gain_db: 'float', iq_phase_deg: 'float', pa_coeffs: 'tuple[complex, ...]', phase_noise_hz: 'float', cfo_ppm: 'float') -> None`

| Parameter | Type | Default |
|---|---|---|
| `iq_gain_db` | `float` | *required* |
| `iq_phase_deg` | `float` | *required* |
| `pa_coeffs` | `tuple[complex, ...]` | *required* |
| `phase_noise_hz` | `float` | *required* |
| `cfo_ppm` | `float` | *required* |


**Attributes:**

- `iq_gain_db`: `float`
- `iq_phase_deg`: `float`
- `pa_coeffs`: `tuple[complex, ...]`
- `phase_noise_hz`: `float`
- `cfo_ppm`: `float`



### class `EqualizerResult`

output: equalized symbols (complex64), one per input symbol, aligned
with the input (the centre tap is the reference). taps: the final
weights. error: |error| per symbol (float64): it falls as the equalizer
converges; its tail is the residual (noise + unremoved ISI).


**Attributes:**

- `output`: `ForwardRef('np.ndarray')`
- `taps`: `ForwardRef('np.ndarray')`
- `error`: `ForwardRef('np.ndarray')`



### class `FECResult`

bits: decoded data bits. corrected: number of bit errors the decoder
corrected (Hamming) or the number of received code bits that disagree
with the re-encoded decision (Viterbi): a channel-error estimate.


**Attributes:**

- `bits`: `ForwardRef('np.ndarray')`
- `corrected`: `ForwardRef('int')`



### class `FrequencyResponse`

A filter's response on a frequency grid.

freqs_hz:            the grid (0..sample_rate/2 for real taps; the full
                     -fs/2..fs/2 for complex taps).
magnitude_db:        20*log10|H|.
phase_rad:           unwrapped phase.
group_delay_samples: -d(phase)/d(omega), in samples (a linear-phase FIR
                     reads (len(taps)-1)/2 everywhere).


**Attributes:**

- `freqs_hz`: `ForwardRef('np.ndarray')`
- `magnitude_db`: `ForwardRef('np.ndarray')`
- `phase_rad`: `ForwardRef('np.ndarray')`
- `group_delay_samples`: `ForwardRef('np.ndarray')`



### class `GainModel`

A radio's gain, as an ordered set of :class:`GainStage`.

Frontend stages are swept for SNR; the last level stage (or, if there is
none, the last frontend stage) is walked for ADC level. Escalation on
clip/too-weak steps the remaining frontend stages in declared order, so
put the cheaper-to-change stage first (LNA before amp).


**Constructor:** `GainModel(self, stages: 'Sequence[GainStage]') -> 'None'`

| Parameter | Type | Default |
|---|---|---|
| `stages` | `Sequence[GainStage]` | *required* |


**Methods:**

#### `by_name(self, name: 'str') -> 'GainStage'`

Return the :class:`GainStage` called ``name``; ``KeyError`` if absent.

| Parameter | Type | Default |
|---|---|---|
| `name` | `str` | *required* |


#### `default_frontend(self) -> 'dict[str, Any]'`

Each frontend stage at its :meth:`GainStage.default_value`, as a dict.


#### `frontend_db(self, combo: 'dict[str, Any]') -> 'float'`

Total frontend gain in dB for a ``{name: value}`` combo (stages not
in ``combo`` contribute nothing).

| Parameter | Type | Default |
|---|---|---|
| `combo` | `dict[str, Any]` | *required* |


#### `frontend_grid(self) -> 'Iterator[dict[str, Any]]'`

Every combination of frontend stage settings, as dicts.


#### `level_stage(self) -> 'GainStage'`

The stage walked for ADC level: the last level stage, or -- when the
radio has none -- the last frontend stage (one knob does both).


#### `min_settings(self) -> 'dict[str, Any]'`

Every stage at its lowest step, as a ``{name: value}`` dict.




### class `GainStage`

One gain control on a radio.

name:    the key the probe expects (e.g. "lna", "vga", "amp", "gain").
steps:   the legal settings, ascending by gain (device values -- ints/floats
         of dB, or booleans for an on/off amp).
role:    "frontend" (improves SNR) or "level" (sets ADC level after SNR).
db:      value -> dB weight, used to rank "less gain" on ties and to size
         level moves. Defaults to float(value); an on/off amp passes its
         own (e.g. 14 dB when True).
default: the value used when this stage is NOT chosen by a quality sweep
         (no quality metric available). None means the lowest step.


**Constructor:** `GainStage(self, name: 'str', steps: 'tuple[Any, ...]', role: 'str', db: 'Callable[..., float]' = <class 'float'>, default: 'object' = None) -> None`

| Parameter | Type | Default |
|---|---|---|
| `name` | `str` | *required* |
| `steps` | `tuple[Any, ...]` | *required* |
| `role` | `str` | *required* |
| `db` | `Callable[..., float]` | `<class 'float'>` |
| `default` | `object` | `None` |


**Methods:**

#### `default_value(self) -> 'Any'`

The setting used when no quality sweep picks this stage: ``default``
if given, otherwise the lowest step.


#### `min_gap(self) -> 'float'`

Smallest positive spacing between consecutive numeric steps.



**Attributes:**

- `name`: `str`
- `steps`: `tuple[Any, ...]`
- `role`: `str`
- `db`: `Callable[..., float]`
- `default`: `object`



### class `LoopDiagnostics`

Per-sample evidence of a recovery loop's behavior.

error:    the loop's error signal each sample (phase error, or timing
          error). Its settling toward ~0 is convergence.
estimate: the running quantity the loop tracks (accumulated phase, or the
          fractional sample offset).
lock:     per-sample boolean trace -- True where the error variance over a
          sliding window is below the lock threshold.
locked:   summary -- True if the loop was locked over the final portion.
          This means the correction SETTLED, not that a signal is there:
          a narrow loop settles on noise too, so pair it with an energy
          or SNR check before trusting the output.


**Constructor:** `LoopDiagnostics(self, error: 'np.ndarray', estimate: 'np.ndarray', lock: 'np.ndarray', locked: 'bool' = False) -> None`

| Parameter | Type | Default |
|---|---|---|
| `error` | `np.ndarray` | *required* |
| `estimate` | `np.ndarray` | *required* |
| `lock` | `np.ndarray` | *required* |
| `locked` | `bool` | `False` |


**Methods:**

#### `to_csv(self, path: 'str | os.PathLike[str]') -> 'str'`

Write the per-sample diagnostics to a CSV (sample, error, estimate,
lock). Useful for plotting convergence outside the library.

| Parameter | Type | Default |
|---|---|---|
| `path` | `str | os.PathLike[str]` | *required* |



**Attributes:**

- `error`: `np.ndarray`
- `estimate`: `np.ndarray`
- `lock`: `np.ndarray`
- `locked`: `bool`



### class `ManchesterResult`

bits: the decoded bits. invalid: per-bit mask, True where the chip
pair had no transition (00 or 11): a chip error or lost alignment; the
bit there is a guess. offset: the chip offset (0 or 1) decoded from.


**Attributes:**

- `bits`: `ForwardRef('np.ndarray')`
- `invalid`: `ForwardRef('np.ndarray')`
- `offset`: `ForwardRef('int')`



### class `PLLResult`

output: the input de-rotated by the loop's phase (a locked tone sits
at 0 Hz, phase 0; complex64). phase_rad: the NCO phase per sample.
freq_hz: the NCO frequency per sample (the tracked tone's frequency
once locked). error: the phase detector output (radians).


**Attributes:**

- `output`: `ForwardRef('np.ndarray')`
- `phase_rad`: `ForwardRef('np.ndarray')`
- `freq_hz`: `ForwardRef('np.ndarray')`
- `error`: `ForwardRef('np.ndarray')`



### class `SquelchResult`

output: the input with closed stretches set to zero (same dtype policy
as the input: complex64 for IQ, float64 for real). open: boolean mask,
True where the squelch was open. power_dbfs: the smoothed power the
decision was made on (float64, per sample).


**Attributes:**

- `output`: `ForwardRef('np.ndarray')`
- `open`: `ForwardRef('np.ndarray')`
- `power_dbfs`: `ForwardRef('np.ndarray')`



### Functions

### `add_cfo(iq: 'Any', sample_rate: 'float', cfo_hz: 'float') -> 'np.ndarray'`

Apply a carrier frequency offset (Hz). OUR code.

Multiplies by a complex exponential at cfo_hz -- the rotation a real link
imposes when the TX and RX oscillators differ. Recoverable on the RX side by
carrier recovery, or measurable with estimate_cfo.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `cfo_hz` | `float` | *required* |


**Returns:** `np.ndarray`



### `add_delay(iq: 'Any', delay_samples: 'int') -> 'np.ndarray'`

Delay the signal by an integer number of samples (zero-pad the front).

Models propagation delay / a late frame start. The output is the same length
as the input (the tail is truncated); negative delay advances. OUR code.

delay_samples must be a whole number: a fractional delay needs an
interpolating filter, which this does not do, and is refused rather than
truncated.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `delay_samples` | `int` | *required* |


**Returns:** `np.ndarray`



### `add_iq_imbalance(iq: 'np.ndarray', gain_db: 'float', phase_deg: 'float') -> 'np.ndarray'`

Apply I/Q gain/phase imbalance: ``r = alpha*s + beta*conj(s)``.

A perfectly balanced up/down-converter has ``gain_db == 0`` and
``phase_deg == 0`` (identity). Real hardware mismatches the I and Q paths
slightly; the resulting ``beta`` term injects a scaled conjugate ("image")
of the signal, and the image-rejection ratio ``|beta/alpha|**2`` is a
device-specific fingerprint.

Parameters
----------
iq : np.ndarray
    Complex baseband input. Not mutated.
gain_db : float
    Gain mismatch between I and Q paths, in dB. 0 = balanced.
phase_deg : float
    Phase mismatch (quadrature error), in degrees. 0 = balanced.

Returns
-------
np.ndarray
    complex64, same length as input.

Notes
-----
With linear gain ``g = 10**(gain_db/20)`` and phase ``phi`` in radians::

    alpha = (1 + g*exp(-j*phi)) / 2
    beta  = (1 - g*exp(+j*phi)) / 2
    r     = alpha*s + beta*conj(s)

This is the standard second-order I/Q imbalance model used by the estimator.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `np.ndarray` | *required* |
| `gain_db` | `float` | *required* |
| `phase_deg` | `float` | *required* |


**Returns:** `np.ndarray`



### `add_noise(iq: 'Any', snr_db: 'float', seed: 'int | None' = None, rng: 'np.random.Generator | None' = None) -> 'np.ndarray'`

Add complex AWGN at a specified SNR (dB) relative to the signal. OUR code.

Measures the signal's mean power, computes the noise power for the requested
SNR, and adds complex Gaussian noise at that level. This is the honest way to
set noise -- by the SNR you want, not an arbitrary amplitude.

seed: int for a reproducible draw, as apply_channel / add_phase_noise take
      it. rng: an existing np.random.Generator to draw from instead (one
      of the two; rng wins if both are given). Neither -> fresh entropy.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `snr_db` | `float` | *required* |
| `seed` | `int | None` | `None` |
| `rng` | `np.random.Generator | None` | `None` |


**Returns:** `np.ndarray`



### `add_pa_nonlinearity(iq: 'np.ndarray', coeffs: 'np.ndarray | Sequence[complex]') -> 'np.ndarray'`

Apply a memoryless power-amplifier nonlinearity (odd-order polynomial).

Models AM/AM and AM/PM distortion as::

    y = sum_k  c_k * x * |x|**(2k)   for k = 0, 1, 2, ...

The linear term ``c_0`` is the small-signal gain; higher terms are the
device-specific compression characteristic. Complex ``c_k`` capture AM/PM
(phase distortion) as well as AM/AM (amplitude distortion).

Parameters
----------
iq : np.ndarray
    Complex baseband input. Not mutated.
coeffs : sequence of complex
    ``[c_0, c_1, c_2, ...]``. ``[1.0]`` is a pure linear passthrough
    (identity gain, no distortion).

Returns
-------
np.ndarray
    complex64, same length as input.

Notes
-----
This is the odd-order-only Taylor form (each term carries an extra
``|x|**2``), which is the standard baseband PA model — even-order products
fall out of band and are not represented here.

.. warning::
    On a **constant-envelope** signal (``|x| = A`` everywhere: GFSK, FSK,
    MSK, unshaped PSK) this entire model collapses to multiplication by
    the single complex constant ``sum_k c_k * A**(2k)`` — indistinguishable
    from a bulk gain/phase, carrying zero fingerprint information. This is
    exact, not an approximation: PA nonlinearity is only observable through
    amplitude *variation* (QAM, OFDM, shaped/filtered transitions, OOK
    edges). Don't expect a PA-linked feature to move on constant-envelope
    captures.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `np.ndarray` | *required* |
| `coeffs` | `np.ndarray | Sequence[complex]` | *required* |


**Returns:** `np.ndarray`



### `add_phase_noise(iq: 'np.ndarray', sample_rate: 'float', linewidth_hz: 'float', seed: 'int | None' = None) -> 'np.ndarray'`

Apply oscillator phase noise as a Wiener (random-walk) phase process.

A free-running oscillator's phase does a random walk; the per-sample phase
increment is zero-mean Gaussian with variance ``2*pi*linewidth/fs``. This
produces a Lorentzian-shaped phase-noise spectrum characterized by the
linewidth, which is device-specific.

Parameters
----------
iq : np.ndarray
    Complex baseband input. Not mutated.
sample_rate : float
    Sample rate (Hz).
linewidth_hz : float
    Oscillator linewidth (Hz). 0 = ideal oscillator (no phase noise).
seed : int, optional
    Seed for the random walk; fixing it makes the result deterministic (so
    one seed == one repeatable "device").

Returns
-------
np.ndarray
    complex64, same length as input.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `np.ndarray` | *required* |
| `sample_rate` | `float` | *required* |
| `linewidth_hz` | `float` | *required* |
| `seed` | `int | None` | `None` |


**Returns:** `np.ndarray`



### `agc(iq: 'Any', mode: 'str' = 'rms', target: 'float' = 1.0, attack: 'float' = 0.01, decay: 'float' = 0.001, max_gain: 'float | None' = None, _initial_gain: 'float' = 1.0, _initial_level: 'float | None' = None) -> 'tuple[np.ndarray, np.ndarray]'`

Apply automatic gain control. Returns (adjusted_iq, gain_trace). OUR code.

Drives the signal level toward `target` with a one-pole tracking loop. The
gain rises slowly when the signal is weak (decay rate) and clamps down
quickly when it's strong (attack rate) -- fast attack avoids clipping, slow
decay avoids pumping on noise. Both rates are in (0, 1]; larger = faster.

mode:     "rms" tracks average power (smoother; good for analog/voice),
          "peak" tracks the running peak (twitchier; better anti-clipping).
target:   the level the loop steers the signal toward (> 0): the rms
          amplitude in "rms" mode, the peak amplitude in "peak" mode.
attack:   tracking rate when the measured level is ABOVE target (gain down).
decay:    tracking rate when the measured level is BELOW target (gain up).
max_gain: optional ceiling on the gain (None = no ceiling; see the module
          note about gain runaway during silence).

Returns:
    adjusted_iq:  iq * gain_trace
    gain_trace:   the per-sample gain that was applied (same length as iq).
                  This is the whole point -- it makes the AGC observable and
                  reversible: iq == adjusted_iq / gain_trace.

The _initial_* args let the streaming AGC stage continue a loop across blocks
and aren't normally set by hand.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `mode` | `str` | `'rms'` |
| `target` | `float` | `1.0` |
| `attack` | `float` | `0.01` |
| `decay` | `float` | `0.001` |
| `max_gain` | `float | None` | `None` |
| `_initial_gain` | `float` | `1.0` |
| `_initial_level` | `float | None` | `None` |


**Returns:** `tuple[np.ndarray, np.ndarray]`



### `am_demod(iq: 'Any', dc_block: 'bool' = True) -> 'np.ndarray'`

Demodulate amplitude modulation: the envelope (magnitude). OUR code.

Returns the real envelope |iq|. With dc_block, the mean (carrier DC) is
removed so the output swings around zero like audio.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `dc_block` | `bool` | `True` |


**Returns:** `np.ndarray`



### `am_modulate(message: 'Any', modulation_index: 'float' = 0.5) -> 'np.ndarray'`

AM-modulate a real message into IQ. Inverse of am_demod. OUR code.

Amplitude modulation rides the message on the carrier envelope:
(1 + k*m) carrier. am_demod recovers it with an envelope detector. Keep
modulation_index <= 1 to avoid over-modulation (envelope going negative,
which the envelope detector can't undo).

message:          real message, roughly [-1, 1].
modulation_index: depth k of modulation (0..1). >1 over-modulates.

Returns complex64 IQ with the message in its magnitude.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `message` | `Any` | *required* |
| `modulation_index` | `float` | `0.5` |


**Returns:** `np.ndarray`



### `apply_channel(iq: 'Any', sample_rate: 'float | None' = None, snr_db: 'float | None' = None, cfo_hz: 'float | None' = None, delay_samples: 'int' = 0, scale: 'float' = 1.0, phase: 'float' = 0.0, seed: 'int | None' = None) -> 'np.ndarray'`

Pass a signal through a simulated channel. OUR code.

Applies, in order: delay -> scale/phase -> CFO -> noise. Every impairment is
explicit and optional; with no impairments set, returns the signal unchanged
(a no-op channel). Units are the ones you reason in:

    snr_db:        target SNR in dB (None = noiseless). Needs nothing else.
    cfo_hz:        carrier frequency offset in Hz (requires sample_rate).
    delay_samples: integer sample delay (propagation / late start).
    scale:         amplitude multiplier (path loss / gain).
    phase:         constant phase rotation in radians.
    seed:          seed the noise RNG for reproducible channels.

Returns the degraded complex64 signal, same length as the input. Pair it with
the chain: modulate -> build_frame -> apply_channel -> demod -> find_frames,
to test how the link holds up before any hardware.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float | None` | `None` |
| `snr_db` | `float | None` | `None` |
| `cfo_hz` | `float | None` | `None` |
| `delay_samples` | `int` | `0` |
| `scale` | `float` | `1.0` |
| `phase` | `float` | `0.0` |
| `seed` | `int | None` | `None` |


**Returns:** `np.ndarray`



### `apply_device_impairments(iq: 'np.ndarray', sample_rate: 'float', device: 'DeviceImpairments', carrier_hz: 'float', seed: 'int | None' = None) -> 'np.ndarray'`

Apply a full device signature to a clean signal.

Order matches the physical chain: PA nonlinearity and I/Q imbalance at the
converter, then oscillator phase noise, then the carrier-frequency offset.
CFO is applied here (rather than deferring to ``add_cfo``) so a device
signature is self-contained; a caller wanting propagation effects layers
``apply_channel`` on top afterwards.

Parameters
----------
iq : np.ndarray
    Clean complex baseband. Not mutated.
sample_rate : float
    Sample rate (Hz).
device : DeviceImpairments
    The signature to stamp on.
carrier_hz : float
    Nominal carrier (Hz), needed to turn ppm into an absolute CFO.
seed : int, optional
    Seed for the phase-noise random walk within this application.

Returns
-------
np.ndarray
    complex64.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `np.ndarray` | *required* |
| `sample_rate` | `float` | *required* |
| `device` | `DeviceImpairments` | *required* |
| `carrier_hz` | `float` | *required* |
| `seed` | `int | None` | `None` |


**Returns:** `np.ndarray`



### `ber_theory(modulation: 'str', ebn0_db: 'Any') -> 'np.ndarray'`

Theoretical AWGN bit error rate at ``ebn0_db`` (scalar or array).

modulation: "bpsk", "qpsk" (Gray), "8psk" (Gray, nearest-neighbour
approximation, tight above ~4 dB), "16qam" (Gray, same approximation),
"dbpsk", "dqpsk" (Gray, exact), "fsk_coherent", "fsk_noncoherent"
(orthogonal binary FSK), "ook_noncoherent" (envelope detection at the
optimum threshold; Eb is the AVERAGE energy per bit).
Returns float64 with the shape of ebn0_db.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `modulation` | `str` | *required* |
| `ebn0_db` | `Any` | *required* |


**Returns:** `np.ndarray`



### `bit_error_rate(bits: 'Any', received: 'Any', max_shift: 'int' = 0, allow_inversion: 'bool' = False) -> 'BERResult'`

Count bit errors between transmitted ``bits`` and ``received``.

max_shift:       also try offsets of the received stream from -max_shift
                 to +max_shift and report the best (a demod that drops or
                 adds a few start-up symbols). 0 compares as given.
allow_inversion: also try the complemented received bits (BPSK/Costas
                 phase ambiguity).
Only the overlap is counted; with a shift that is fewer than len(bits).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `received` | `Any` | *required* |
| `max_shift` | `int` | `0` |
| `allow_inversion` | `bool` | `False` |


**Returns:** `BERResult`



### `bpsk_demod(iq: 'Any', normalize_phase: 'bool' = True) -> 'DemodResult'`

Demodulate binary phase-shift keying (coherent-ish). OUR code.

BPSK encodes bits as 0 or pi phase. With the carrier already at baseband and
roughly phase-aligned, the sign of the real part recovers the bits. This is
a SIMPLE demod: it assumes the signal is already carrier-aligned (no Costas
loop / carrier recovery). For captures with a residual carrier offset,
correct it first (see estimate_cfo / frequency_shift) -- the library does
not auto-recover the carrier.

normalize_phase: remove a CONSTANT phase offset first, by rotating by
-angle(mean(iq**2))/2. Squaring removes the data, so this works on any
bit pattern, but it cannot tell theta from theta + pi: an offset beyond
+/-90 degrees comes out inverted (all bits flipped). Resolve that with a
known preamble or use DBPSK. It does nothing for a frequency offset.

Returns DemodResult(bits, soft): bits uint8 (0/1), soft the real-part
decision statistic (useful for confidence / plotting a constellation).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `normalize_phase` | `bool` | `True` |


**Returns:** `DemodResult`



### `bpsk_modulate(bits: 'Any', samples_per_symbol: 'int' = 1, pulse_shaping: 'bool' = False, beta: 'float' = 0.35, span_symbols: 'int' = 8, pad_symbols: 'int' = 0) -> 'np.ndarray'`

BPSK: bit 1 -> +1, bit 0 -> -1 (phase 0 or pi). Inverse of bpsk_demod.

Carries one bit per symbol in the carrier phase. With pulse_shaping=False the
symbols are held rectangular (sps samples each); with pulse_shaping=True they
are RRC-shaped for a bandlimited spectrum (use a matched RRC filter on
receive). bpsk_demod recovers bits from the real part's sign: positive is
a 1, negative a 0 -- the mapping above is that convention, written out.

bits:               sequence of 0/1.
samples_per_symbol: samples per symbol (1 = one sample per symbol).
pulse_shaping:      RRC-shape the symbols if True.

Returns complex64 baseband.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | `1` |
| `pulse_shaping` | `bool` | `False` |
| `beta` | `float` | `0.35` |
| `span_symbols` | `int` | `8` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `build_frame(payload: 'Any', sync: 'Any | None' = None, preamble_bits: 'int' = 32) -> 'np.ndarray'`

Build a complete frame from a payload. Returns a bit array (0/1). OUR code.

Layout: [preamble][sync][length:1 byte][payload][crc16:2 bytes].
The length byte limits a single frame to 255 payload bytes; split larger
messages across frames yourself.

payload:        bytes-like (bytes, bytearray, or a list of ints 0..255).
sync:           the sync word bits (default DEFAULT_SYNC).
preamble_bits:  number of alternating preamble bits.

The CRC covers the length byte and the payload, so a receiver validates both.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `payload` | `Any` | *required* |
| `sync` | `Any | None` | `None` |
| `preamble_bits` | `int` | `32` |


**Returns:** `np.ndarray`



### `capture_health(iq: 'Any', sample_rate: 'float', channel_bw_hz: 'float | None' = None, adc_bits: 'int' = 8, min_counts: 'float' = 4.0, min_excess_db: 'float' = 3.0, nfft: 'int' = 8192, max_clip_fraction: 'float' = 0.001, max_dc_ratio: 'float' = 1.0) -> 'dict[str, Any]'`

Assess whether a recording actually contains a signal. OUR code.

Answers the question that precedes all DSP: is there anything in this
file? Nearly every "it ran without errors but the output is silent or
sounds like hiss" report is a property of the recording -- an antenna
that wasn't connected, gain set too low, or a capture tuned somewhere
with nothing on it -- and no amount of processing recovers a signal that
was never recorded.

Four independent checks, each with its threshold HERE so that every
consumer (the gain search, the collection tools, a bridge gating a
recording) applies the same one rather than re-deriving it:

``clip_fraction``
    Fraction of samples with |I| or |Q| at the converter's last code on
    either rail (+127 or -128 for 8 bits; the threshold is
    (full_scale - 1) / full_scale in normalized units). Clipping destroys information the way
    under-driving does not -- it cannot be undone downstream -- so it
    is the worst verdict. ``max_clip_fraction`` 1e-3 (0.1%) tolerates
    the occasional spike a strong adjacent signal produces.

``adc_counts``
    How much of the digitizer's range the recording used, recovered by
    scaling the normalized peak back up by the converter's full scale.
    A capture peaking at a couple of counts out of 127 is quantization
    noise; there is no signal in it at any gain setting downstream.

    Measured per component, as max(|I|, |Q|), because I and Q are
    quantized by separate converters and clipping happens to each of
    them independently. The complex magnitude |I + jQ| would read up to
    sqrt(2) higher and can exceed full scale outright -- a sample at
    I=127, Q=127 is 179 by that measure, which is not a number any 8-bit
    converter can produce.

``channel_excess_db``
    Power inside the channel -- ``channel_bw_hz`` wide, centred on DC --
    relative to the noise floor in a band beside it. A real carrier is a
    hump standing above its surroundings; a flat spectrum means nothing
    is there. Skipped when channel_bw_hz is None or the capture is too
    short to average.

``dc_ratio``
    |mean| of the complex samples over the rms of what is left after the
    mean is removed: DC power against everything-else power. A
    direct-conversion receiver always has SOME DC (the HackRF's spike;
    see docs/DC_SPIKE.md, typically a few % of rms), so a small ratio is
    normal. A ratio above ``max_dc_ratio`` (1.0: more DC than signal) is
    a stuck or saturated front end, a muted stream, or a capture of
    nothing but the LO -- the "stuck_dc" verdict.

Args:
    iq:          complex samples normalized to +/-1 (as sources return).
    sample_rate: Hz, used to place the channel band.
    channel_bw_hz:  FULL width in Hz of the channel of interest, centred
                 on 0 Hz (200e3 for a broadcast FM station) -- the same
                 meaning as in ``channelize``. None skips the spectral
                 check.
    adc_bits:    converter width; 8 for HackRF's ci8. Counts scale is
             2**(adc_bits-1) = 128, matching the loader's /128
             normalization, so a full-scale sample reads as +/-128.
    min_counts:  ADC counts below which the capture is called empty.
    min_excess_db: in-band excess below which no carrier is called.
    nfft:        FFT size for the averaged spectrum.

Returns a dict with:
  ``verdict``  one of HEALTH_VERDICTS -- "clipping", "under_driven",
               "stuck_dc", "no_carrier" or "ok" -- the WORST failing
               check, in that order. Key off this, not off the numbers.
  ``ok``       ``verdict == "ok"``.
  ``clip_fraction``, ``adc_counts``, ``peak_dbfs``, ``dc_offset`` (|mean|,
               normalized units), ``dc_ratio``, ``channel_excess_db``
               (None when channel_bw_hz is None or the capture is shorter
               than 4 * nfft -- "not computed", never "no carrier").
  ``reasons``  one sentence per failing check, empty when ok.

This is a screening tool, not a detector. A signal far weaker than the
noise floor in the channel -- spread spectrum below the noise, say --
will be reported as absent, which is the right answer for "can I demod
this directly" and the wrong one for "is there anything here at all."


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `channel_bw_hz` | `float | None` | `None` |
| `adc_bits` | `int` | `8` |
| `min_counts` | `float` | `4.0` |
| `min_excess_db` | `float` | `3.0` |
| `nfft` | `int` | `8192` |
| `max_clip_fraction` | `float` | `0.001` |
| `max_dc_ratio` | `float` | `1.0` |


**Returns:** `dict[str, Any]`



### `carrier_recovery(iq: 'Any', method: 'str' = 'costas', order: 'int' = 2, loop_bw: 'float' = 0.01, damping: 'float' = 0.707, diagnostics: 'bool' = False, csv_path: 'str | os.PathLike[str] | None' = None, lock_threshold: 'float' = 0.05) -> 'np.ndarray | tuple[np.ndarray, LoopDiagnostics]'`

Track and remove residual carrier phase/frequency offset. OUR code.

Returns a phase-corrected copy of iq (constellation de-rotated). With
diagnostics=True, returns (corrected, LoopDiagnostics). With csv_path set,
also writes the diagnostics CSV.

method:
  "costas"            : a Costas loop -- data-independent phase tracking.
                        order=2 for BPSK, order=4 for QPSK (the phase error
                        detector matches the modulation's symmetry).
  "decision_directed" : uses the nearest-symbol decision to form the error;
                        simpler, better at high SNR, needs order too.
loop_bw, damping: second-order loop filter parameters. Smaller loop_bw =
  slower but steadier lock. These are exposed on purpose.
order: 2 (BPSK-like) or 4 (QPSK-like) phase symmetry.

Measured behaviour at the defaults (loop_bw 0.01, damping 0.707), on clean
unit-rate symbols -- these numbers are pinned by tests/test_sync.py:
  pull-in range (CFO the loop acquires unaided): order 2 up to ~0.02
    cycles/sample, order 4 up to ~0.01 cycles/sample. Beyond that, remove
    the bulk of the offset first (estimate_cfo + frequency_shift) and let
    the loop clean up the residual.
  lock time for a 0.7 rad phase step: ~50 samples (order 2), ~200 (order 4).
  amplitude: the Costas detectors are normalized by the input rms, so the
    loop behaves identically at 0.01x and 100x full scale.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `method` | `str` | `'costas'` |
| `order` | `int` | `2` |
| `loop_bw` | `float` | `0.01` |
| `damping` | `float` | `0.707` |
| `diagnostics` | `bool` | `False` |
| `csv_path` | `str | os.PathLike[str] | None` | `None` |
| `lock_threshold` | `float` | `0.05` |


**Returns:** `np.ndarray | tuple[np.ndarray, LoopDiagnostics]`



### `channelize(iq: 'Any', sample_rate: 'float', offset_hz: 'float', channel_bw_hz: 'float', decim: 'int | None' = None, compensate_delay: 'bool' = True) -> 'tuple[np.ndarray, float]'`

Extract the single channel at offset_hz with bandwidth channel_bw_hz. OUR code.

channel_bw_hz is the FULL width of the channel (the filter keeps
+/- channel_bw_hz / 2 around offset_hz), as everywhere in the library.

tune -> lowpass -> decimate. Returns (channel_iq, new_sample_rate). decim
defaults to the largest integer that keeps the channel comfortably inside
the new Nyquist (new rate >= ~2.5x the channel bandwidth).

Delay: compensated by default -- output sample m is input time
m * decim, so the channel lines up with the capture it came from (and with
annotations, burst indices, or another channel extracted the same way).
With compensate_delay=False both stages are causal, as a real-time chain
would produce them: the channel filter (201 taps) delays by 100 input
samples and the decimator by a further 10 output samples.

Use this when you want one specific channel at an arbitrary offset/width.
For splitting the whole band into a uniform grid, use channelize_bank.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `offset_hz` | `float` | *required* |
| `channel_bw_hz` | `float` | *required* |
| `decim` | `int | None` | `None` |
| `compensate_delay` | `bool` | `True` |


**Returns:** `tuple[np.ndarray, float]`



### `channelize_bank(iq: 'Any', sample_rate: 'float', n_channels: 'int', decim: 'int | None' = None, taps_per_channel: 'int' = 12, compensate_delay: 'bool' = True) -> 'tuple[np.ndarray, float, np.ndarray]'`

Split the band into n_channels equal channels via a polyphase filterbank.

Produces N evenly-spaced channels each sample_rate/N wide, in one efficient
pass. Always returns the 3-tuple (channels, new_sample_rate, center_freqs)
-- a flag that changed the return arity was removed in 0.3.0:
    channels:     complex64 array of shape (n_channels, n_out_samples).
                  Row k is the channel centered at center_freqs[k].
    new_rate:     the per-channel output sample rate.
    center_freqs: the center frequency of each channel, in Hz relative to
                  the capture center, ordered low->high.

decim sets the sampling scheme (D = decim, must divide N):
    decim = n_channels (default)  -> critically sampled: each channel output
        at rate/N. Standard and most efficient. The channel's transition
        band (where the prototype rolls off, just outside +/- rate/2N)
        aliases back into the channel: a signal straddling a boundary is
        folded, not just attenuated.
    decim = n_channels // 2       -> oversampled by 2: output at rate/(N/2)
        per channel, so the transition band is carried unaliased and a
        channel can be filtered or re-centered downstream without the
        fold. Costs 2x the output samples. This is a true polyphase
        oversampled bank (the commutator advances D samples per frame and
        channel k is rotated by exp(-j*2*pi*k*m*D/N) per frame), not an
        interpolation of the critically-sampled output -- an earlier
        version did the latter, which added no alias protection.
Any divisor of N works; N and N//2 are the usual choices.

The prototype is a lowpass with cutoff at the channel half-width; taps_per_channel
sets its length (N * taps_per_channel taps total) -- more = sharper channel
edges, more compute.

Delay (compensate_delay):
    True (default) -> the prototype's group delay is removed: output
        frame m of every channel is input time m * decim, there are
        ceil(len(iq) / decim) frames, and row k equals "mix the input
        down by center_freqs[k], filter with the prototype centred,
        keep every decim-th sample" -- the same convention as
        ``channelize`` and ``decimate``, so the two can be compared or
        mixed sample for sample. (The prototype has an even number of
        taps, so "centred" carries the half-sample offset
        ``fir_apply_centered`` has for an even-length filter.)
    False -> the causal bank, as a streaming implementation produces it:
        frame m is referenced to input sample m * decim + N - 1 (the
        last sample of the m-th input block when decim = N), the content
        is later than that reference by the prototype's group delay,
        (N * taps_per_channel - 1) / 2 input samples, there are
        (len(iq) - N) // decim + 1 frames, and each channel carries a
        fixed phase offset (the constant part of the mixer phase is
        dropped).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `n_channels` | `int` | *required* |
| `decim` | `int | None` | `None` |
| `taps_per_channel` | `int` | `12` |
| `compensate_delay` | `bool` | `True` |


**Returns:** `tuple[np.ndarray, float, np.ndarray]`



### `cic_decimate(iq: 'Any', factor: 'int', stages: 'int' = 3, delay: 'int' = 1) -> 'np.ndarray'`

Cascaded integrator-comb decimator, unity DC gain. OUR code.

The multiplier-free decimator that FPGAs and SDR firmware use for large
rate changes: ``stages`` moving sums of length factor*delay, then keep
every ``factor``-th sample. Its response is |sinc|^stages: nulls at
every multiple of the output rate (where aliases would land), but a
passband droop (-0.7 dB at 1/8 of the output rate, -2.7 dB at 1/4 for 3
stages). Use it for the big first step and a short FIR (decimate, or
frequency_response to design a droop compensator) for the last 2-4x.
Computed as running sums in float64 (no integer wrap to manage).
Causal: delay of stages*(factor*delay - 1)/2 input samples.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `factor` | `int` | *required* |
| `stages` | `int` | `3` |
| `delay` | `int` | `1` |


**Returns:** `np.ndarray`



### `cma_equalize(symbols: 'Any', num_taps: 'int' = 11, mu: 'float' = 0.001, modulus: 'float | None' = None) -> 'EqualizerResult'`

Constant-modulus (Godard p=2) blind equalizer. OUR code.

Adapts so that |output|^2 approaches ``modulus`` (default 1, right for
any PSK; for 16-QAM use E|s|^4 / E|s|^2 = 1.32 in unit-power scale).
Phase-blind: the output can be rotated by any constant, so follow with
carrier_recovery (or resolve against a known preamble). The input is
scaled to unit rms first. mu around 1e-3..1e-2; too large diverges.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `num_taps` | `int` | `11` |
| `mu` | `float` | `0.001` |
| `modulus` | `float | None` | `None` |


**Returns:** `EqualizerResult`



### `compute_cal_offset(iq: 'Any', known_dbm: 'float', frequency_hz: 'float | None' = None, conditions: 'dict[str, Any] | None' = None, notes: 'str' = '', drift_warn_hz: 'float' = 5000000.0) -> 'Calibration'`

Derive a calibration from a measurement of a KNOWN-power reference.

Feed in `iq` captured from a calibrated source whose true power is
`known_dbm` (e.g. a signal generator set to -30 dBm), and this returns a
ready-to-use Calibration stamped with the conditions you pass:

    offset = known_dbm - power_dbfs(reference_iq)

Record the conditions honestly -- the offset is only valid at the gain and
frequency this reference was captured at. Example:

    cal = compute_cal_offset(ref_iq, known_dbm=-30.0,
                             frequency_hz=433.92e6,
                             conditions={"lna": 16, "vga": 20, "amp": False})
    cal.save("hackrf_433.cal.json")
    ...
    cal = Calibration.load("hackrf_433.cal.json")
    dbm = cal.power_dbm(capture, at_frequency_hz=433.92e6)

Returns a Calibration. The measurement should be on a steady reference tone;
a noisy or fluctuating source gives a noisy offset. Raises ValueError if
the reference capture is empty or all zeros: there is no power to compare
against, and the "offset" would be infinite or meaningless.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `known_dbm` | `float` | *required* |
| `frequency_hz` | `float | None` | `None` |
| `conditions` | `dict[str, Any] | None` | `None` |
| `notes` | `str` | `''` |
| `drift_warn_hz` | `float` | `5000000.0` |


**Returns:** `Calibration`



### `conv_encode(bits: 'Any', polys: 'Any' = (121, 91), constraint_length: 'int' = 7, terminate: 'bool' = True) -> 'np.ndarray'`

Convolutional encoder. Rate 1/len(polys); outputs are interleaved
(g0, g1, ... per input bit). Generators in the usual octal convention:
the MSB taps the current input. The default is the K = 7 (171, 133)
code. terminate=True appends K-1 zeros so the trellis ends in state 0
(``viterbi_decode(..., terminated=True)``).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `polys` | `Any` | `(121, 91)` |
| `constraint_length` | `int` | `7` |
| `terminate` | `bool` | `True` |


**Returns:** `np.ndarray`



### `convolve(a: 'Any', b: 'Any', mode: "Literal['full', 'same', 'valid']" = 'full') -> 'np.ndarray'`

Convolution of two signals. OUR code (thin, for a uniform API).

Unlike correlate, convolution does NOT conjugate -- it's the filtering
operation. Provided alongside correlate so the distinction is explicit and
both are first-class. Integer input is promoted to float64 first.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `a` | `Any` | *required* |
| `b` | `Any` | *required* |
| `mode` | `Literal['full', 'same', 'valid']` | `'full'` |


**Returns:** `np.ndarray`



### `correct_fm_cfo(iq: 'Any', sample_rate: 'float', cfo_hz: 'float | None' = None, **kwargs: 'Any') -> 'tuple[np.ndarray, float]'`

Remove a broadcast-FM carrier frequency offset. OUR code.

If ``cfo_hz`` is None it is measured with ``estimate_fm_cfo`` (any keyword
arguments are forwarded to it). The correction is a frequency shift by
``-cfo_hz`` -- ``frequency_shift(iq, sample_rate, -cfo_hz)`` -- which brings
the carrier back to center. Estimating and correcting are separated on
purpose (``estimate_fm_cfo`` never mutates data), and this is the
convenience that does both in one call for the common case.

Returns ``(corrected_iq, cfo_hz)`` so the applied correction is visible to
the caller. When the offset cannot be estimated (capture too short or rate
too low), returns the input unchanged with ``cfo_hz = 0.0``.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `cfo_hz` | `float | None` | `None` |
| `kwargs` (**kwargs) | `Any` | *required* |


**Returns:** `tuple[np.ndarray, float]`



### `correct_iq_imbalance(iq: 'Any', gain_db: 'float | None' = None, phase_deg: 'float | None' = None) -> 'np.ndarray'`

Remove I/Q gain and phase imbalance. OUR code.

Known imbalance (gain_db and phase_deg given, in add_iq_imbalance's
convention): the exact inverse,
``s = (conj(alpha)*r - beta*conj(r)) / (|alpha|^2 - |beta|^2)``.

Blind (both None): ``y = r + w*conj(r)`` with w chosen so that
``E[y^2] = 0``, the smaller root of
``conj(c)*w^2 + 2*P*w + c = 0`` (``c = E[r^2]``, ``P = E[|r|^2]``).
For a proper signal (``E[s^2] = 0``: QPSK, M-PSK for M > 2, QAM, FSK,
noise, any mix of signals at different frequencies) that removes the
image completely, whatever the carrier phase. The result is the true
signal times a complex constant close to 1 (an amplitude and rotation
that the rest of a receiver absorbs anyway).

Blind correction is WRONG for an improper signal: BPSK, OOK, AM, a lone
tone at 0 Hz -- their E[s^2] is not zero, and the correction would
"remove" part of the signal. A wideband capture with several signals is
proper even if one of them is BPSK. Remove DC first (remove_dc): a DC
offset is improper too.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `gain_db` | `float | None` | `None` |
| `phase_deg` | `float | None` | `None` |


**Returns:** `np.ndarray`



### `correlate(a: 'Any', b: 'Any', mode: "Literal['full', 'same', 'valid']" = 'full') -> 'np.ndarray'`

Cross-correlation of two signals, conjugation handled correctly. OUR code.

np.correlate already conjugates its second argument for complex input -- a
well-known footgun (conjugating it yourself double-conjugates and breaks the
result). This wrapper exists so that subtlety lives in ONE place. Returns
the complex cross-correlation; take np.abs for a magnitude.

mode: "full", "same", or "valid" (as numpy). Integer input is promoted to
float64 first, so int8/int16 samples cannot overflow.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `a` | `Any` | *required* |
| `b` | `Any` | *required* |
| `mode` | `Literal['full', 'same', 'valid']` | `'full'` |


**Returns:** `np.ndarray`



### `crc16(data: 'Any') -> 'int'`

CRC-16/CCITT-FALSE over a bytes-like input. OUR code.

A standard 16-bit CRC (poly 0x1021, init 0xFFFF). Used to detect whether a
received payload is intact. Not cryptographic -- just error detection.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `data` | `Any` | *required* |


**Returns:** `int`



### `cw_decode(bits: 'Any', samples_per_symbol: 'float') -> 'str'`

Decode Morse (CW) from a sliced on/off stream. OUR code.

CW is on-off keying at audio rates: a "dit" is one unit on, a "dah" is three
units on, with one-unit gaps inside a character, three-unit gaps between
characters, and seven-unit gaps between words. Given a 0/1 stream and the
unit length (samples_per_symbol = one dit), this groups the on/off runs into
dits/dahs and gaps, then looks up the characters.

Front end: get the on/off stream from ook_envelope + ook_slice on a
tone-filtered capture, and estimate samples_per_symbol from the shortest
"on" run (one dit). Returns the decoded text string.

Honest note: CW timing is famously loose (hand-keyed sending varies), so the
unit estimate and the dit/dah threshold may need tuning on real signals.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `float` | *required* |


**Returns:** `str`



### `cw_encode(text: 'str', samples_per_symbol: 'int') -> 'np.ndarray'`

Key a text message as Morse (CW): the on/off stream. Inverse of cw_decode.

Standard (PARIS) timing, in units of one dit: dit 1 on, dah 3 on, 1 off
inside a character, 3 off between characters, 7 off between words. The
result is a uint8 0/1 array with samples_per_symbol samples per unit,
starting with the first dit or dah and ending with the last; add silence
around it as needed. Speed: a dit of 1.2 / wpm seconds is wpm words per
minute, so samples_per_symbol = sample_rate * 1.2 / wpm.

To transmit: multiply a carrier by it (CW, for an SSB/CW receiver), or
multiply an audio tone by it and fm_modulate that (MCW, which an FM
receiver hears as a keyed tone).

text: letters, digits and the punctuation cw_decode knows (. , ? / ! + =),
      case-insensitive; any run of whitespace is one word gap. Anything
      else raises ValueError naming the character.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `text` | `str` | *required* |
| `samples_per_symbol` | `int` | *required* |


**Returns:** `np.ndarray`



### `dbpsk_demod(symbols: 'Any') -> 'DemodResult'`

Demodulate differential BPSK. OUR code.

Differential PSK encodes bits in phase CHANGES between consecutive symbols,
not absolute phase. That's the whole point: it needs NO carrier recovery,
because a constant phase offset cancels when you compare adjacent symbols.
This makes it robust and a good fit for block processing.

Takes symbol-spaced samples (one per symbol -- use symbol_sync first if you
have oversampled data). A bit is 0 if the phase barely changed, 1 if it
flipped by ~pi. Returns (bits, soft) where soft is the real part of the
differential product (sign gives the bit, magnitude gives confidence).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |


**Returns:** `DemodResult`



### `dbpsk_modulate(bits: 'Any', samples_per_symbol: 'int' = 1, pulse_shaping: 'bool' = False, beta: 'float' = 0.35, span_symbols: 'int' = 8, pad_symbols: 'int' = 0) -> 'np.ndarray'`

Differential BPSK: bit 1 flips the phase by pi, bit 0 keeps it.
A reference symbol (phase 0) goes first, so N bits give N + 1 symbols;
dbpsk_demod returns the N bits from them. Needs no carrier phase on
receive.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | `1` |
| `pulse_shaping` | `bool` | `False` |
| `beta` | `float` | `0.35` |
| `span_symbols` | `int` | `8` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `decide_symbols(rx_symbols: 'np.ndarray', constellation: 'np.ndarray') -> 'np.ndarray'`

Nearest-constellation-point decision for each received symbol.

A pure, fully vectorized minimum-distance slicer. Provided so callers who
have received symbols but not the ideal decisions can obtain ``s_hat``
without hiding the decision inside another function.

Parameters
----------
rx_symbols : np.ndarray
    Complex received symbols (one sample per symbol). Not mutated.
constellation : np.ndarray
    Complex array of the ideal constellation points.

Returns
-------
np.ndarray
    Complex array, same length as ``rx_symbols``, each entry one of the
    constellation points.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `rx_symbols` | `np.ndarray` | *required* |
| `constellation` | `np.ndarray` | *required* |


**Returns:** `np.ndarray`



### `decimate(iq: 'Any', factor: 'int', half_len: 'int' = 10, compensate_delay: 'bool' = True) -> 'np.ndarray'`

Lowpass then keep every ``factor``-th sample. OUR code (via resample).

Delay: compensated by default -- output sample m is input time
m * factor. With compensate_delay=False the output is the causal
filter's, later by half_len output samples (see resample_poly).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `factor` | `int` | *required* |
| `half_len` | `int` | `10` |
| `compensate_delay` | `bool` | `True` |


**Returns:** `np.ndarray`



### `deemphasis(audio: 'Any', sample_rate: 'float', tau_us: 'float' = 75.0) -> 'np.ndarray'`

Single-pole de-emphasis filter for broadcast FM audio. OUR code.

Broadcast FM pre-emphasizes high frequencies before transmission; the
receiver must de-emphasize them back with a one-pole lowpass whose corner
is 1/(2*pi*tau). See deemphasis_coefficients for the discretization.
tau_us: time constant (75 us in the Americas/Korea, 50 us elsewhere).

Returns float64 audio the same length as the input. Stateless (zero
initial conditions); StreamingDeemphasis carries the filter state across
blocks.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `audio` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `tau_us` | `float` | `75.0` |


**Returns:** `np.ndarray`



### `descramble(bits: 'Any', taps: 'Any' = (7, 4), seed: 'Any' = None) -> 'np.ndarray'`

Inverse of ``scramble``: x[n] = y[n] XOR y[n - d1] XOR ... A wrong
seed only corrupts the first m (= max tap) bits.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `taps` | `Any` | `(7, 4)` |
| `seed` | `Any` | `None` |


**Returns:** `np.ndarray`



### `design_bandpass(sample_rate: 'float', low_hz: 'float', high_hz: 'float', num_taps: 'int' = 101, window: 'Any' = 'hamming') -> 'np.ndarray'`

Design a bandpass FIR passing low_hz..high_hz. Returns tap coefficients.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `sample_rate` | `float` | *required* |
| `low_hz` | `float` | *required* |
| `high_hz` | `float` | *required* |
| `num_taps` | `int` | `101` |
| `window` | `Any` | `'hamming'` |


**Returns:** `np.ndarray`



### `design_bandstop(sample_rate: 'float', low_hz: 'float', high_hz: 'float', num_taps: 'int' = 101, window: 'Any' = 'hamming') -> 'np.ndarray'`

Design a bandstop FIR rejecting low_hz..high_hz. Returns tap coefficients.

Real taps, so on complex IQ it rejects the band at BOTH +f and -f. To
remove a single interferer at one frequency of a complex signal, use
``notch`` instead. The length is made odd if it is not (a bandstop must
pass Nyquist, which an even-length linear-phase FIR cannot).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `sample_rate` | `float` | *required* |
| `low_hz` | `float` | *required* |
| `high_hz` | `float` | *required* |
| `num_taps` | `int` | `101` |
| `window` | `Any` | `'hamming'` |


**Returns:** `np.ndarray`



### `design_highpass(sample_rate: 'float', cutoff_hz: 'float', num_taps: 'int' = 101, window: 'Any' = 'hamming') -> 'np.ndarray'`

Design a highpass FIR. Returns tap coefficients.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `sample_rate` | `float` | *required* |
| `cutoff_hz` | `float` | *required* |
| `num_taps` | `int` | `101` |
| `window` | `Any` | `'hamming'` |


**Returns:** `np.ndarray`



### `design_iir(sample_rate: 'float', cutoff_hz: 'Any', order: 'int' = 4, btype: 'str' = 'lowpass', ftype: 'str' = 'butter', ripple_db: 'float' = 1.0, stop_db: 'float' = 60.0) -> 'np.ndarray'`

Design an IIR filter as second-order sections. Returns an (n, 6) SOS array.

cutoff_hz: one edge (lowpass/highpass) or [low, high] (bandpass/bandstop).
           What the edge means depends on the type (scipy's convention):
           the -3 dB point for "butter" and "bessel"; the end of the
           ripple band (-ripple_db) for "cheby1" and "ellip"; the START
           of the stopband (-stop_db) for "cheby2", whose passband
           therefore ends below cutoff_hz.
order:     filter order (per edge for band filters, as in scipy).
ftype:     "butter" (maximally flat), "cheby1" (passband ripple_db),
           "cheby2" (stopband stop_db down), "ellip" (both: the sharpest
           for an order), "bessel" (flattest group delay).

Second-order sections, not (b, a) polynomials: a high-order filter in
polynomial form loses its poles to rounding (an 8th-order Butterworth
at 1 % of the sample rate is already unstable as (b, a)). Apply with
``iir_apply`` / ``iir_apply_zero_phase``, inspect with
``frequency_response``.

An IIR does far more per tap than an FIR, at the price of a nonlinear
phase (a delay that varies with frequency). Prefer an FIR when the
signal's phase matters (digital symbols, stereo) and an IIR for cheap,
sharp audio or envelope filtering.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `sample_rate` | `float` | *required* |
| `cutoff_hz` | `Any` | *required* |
| `order` | `int` | `4` |
| `btype` | `str` | `'lowpass'` |
| `ftype` | `str` | `'butter'` |
| `ripple_db` | `float` | `1.0` |
| `stop_db` | `float` | `60.0` |


**Returns:** `np.ndarray`



### `design_lowpass(sample_rate: 'float', cutoff_hz: 'float', num_taps: 'int' = 101, window: 'Any' = 'hamming') -> 'np.ndarray'`

Design a lowpass FIR. Returns tap coefficients (numpy array).

sample_rate: Hz. First, as everywhere in the library: the sample rate
             comes before any frequency argument.
cutoff_hz:   passband edge in Hz.
num_taps:    filter length (odd recommended for a linear-phase Type-I FIR).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `sample_rate` | `float` | *required* |
| `cutoff_hz` | `float` | *required* |
| `num_taps` | `int` | `101` |
| `window` | `Any` | `'hamming'` |


**Returns:** `np.ndarray`



### `detect_peak(signal: 'Any', template: 'Any', threshold: 'float | None' = None) -> 'tuple[int | None, float]'`

Run a matched filter and return the best-match index (and its value).

threshold: if given, returns (index, value) only when the peak exceeds it,
else (None, value). Without a threshold, always returns the argmax.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `signal` | `Any` | *required* |
| `template` | `Any` | *required* |
| `threshold` | `float | None` | `None` |


**Returns:** `tuple[int | None, float]`



### `differential_decode(bits: 'Any', initial: 'int' = 0) -> 'np.ndarray'`

x[n] = y[n] XOR y[n-1], with y[-1] = initial. Inverse of
differential_encode, and indifferent to the stream being inverted (only
the first bit, which depends on ``initial``, changes).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `initial` | `int` | `0` |


**Returns:** `np.ndarray`



### `differential_encode(bits: 'Any', initial: 'int' = 0) -> 'np.ndarray'`

y[n] = y[n-1] XOR x[n], with y[-1] = initial. Same length as bits.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `initial` | `int` | `0` |


**Returns:** `np.ndarray`



### `dqpsk_demod(symbols: 'Any') -> 'DemodResult'`

Demodulate differential QPSK. OUR code.

The QPSK analogue of DBPSK: 2 bits per symbol encoded in the phase CHANGE
(one of four ~90-degree steps), so it also needs no carrier recovery. Takes
symbol-spaced samples; returns (bits, phase_diffs) where bits is a uint8
array (2 per symbol, MSB first) and phase_diffs are the raw differential
angles for inspection.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |


**Returns:** `DemodResult`



### `dqpsk_modulate(bits: 'Any', samples_per_symbol: 'int' = 1, pulse_shaping: 'bool' = False, beta: 'float' = 0.35, span_symbols: 'int' = 8, pad_symbols: 'int' = 0) -> 'np.ndarray'`

Differential QPSK: each Gray-coded bit pair is a phase STEP of
0 / +90 / 180 / -90 degrees (00, 01, 11, 10), dqpsk_demod's convention.
A reference symbol goes first (N bits -> N/2 + 1 symbols).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | `1` |
| `pulse_shaping` | `bool` | `False` |
| `beta` | `float` | `0.35` |
| `span_symbols` | `int` | `8` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `dsb_sc_demod(iq: 'Any', sample_rate: 'float', bfo_hz: 'float' = 0.0) -> 'np.ndarray'`

Demodulate double-sideband suppressed-carrier (DSB-SC). OUR code.

DSB-SC is AM with the carrier removed -- both sidebands, no carrier spike.
With the carrier suppressed there's no envelope to follow, so recovery needs
a coherent reference. For a complex baseband capture centered on the
(suppressed) carrier, the real part IS the message (the two sidebands beat
back together). A bfo_hz shift fine-tunes if the center is slightly off.

This is the conceptual midpoint between AM (carrier present, envelope) and
SSB (one sideband): DSB-SC keeps both sidebands but drops the carrier.
Returns the real demodulated message.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `bfo_hz` | `float` | `0.0` |


**Returns:** `np.ndarray`



### `dsss_despread(iq: 'Any', code: 'Any', samples_per_chip: 'int' = 1) -> 'np.ndarray'`

Despread a DSSS signal using a KNOWN spreading code. OUR code.

Multiplies the signal by the (time-aligned) spreading code and integrates
over each code period to recover the underlying data symbols. This is the
correlation-with-known-code approach -- it works because the code correlates
with itself and averages noise/interference down.

code: the spreading sequence (e.g. a PN sequence), as +/-1 or complex chips.
samples_per_chip: how many signal samples per code chip (if oversampled).

Returns the despread data symbols (one per full code period). You must
provide the code and rough alignment -- the library does not search for an
unknown code (that's out of scope). For alignment search, slide the code
with core.correlate and pick the peak.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `code` | `Any` | *required* |
| `samples_per_chip` | `int` | `1` |


**Returns:** `np.ndarray`



### `edges(bits: 'Any') -> 'tuple[np.ndarray, np.ndarray, np.ndarray]'`

Indices where a 0/1 stream transitions, and the run lengths. OUR code.

Returns (transition_indices, run_lengths, run_values): the sample index of
each transition, how many samples each run lasted, and whether that run was
0 or 1. The building block for recovering symbol timing from a sliced
on/off stream.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |


**Returns:** `tuple[np.ndarray, np.ndarray, np.ndarray]`



### `error_vector(rx_symbols: 'np.ndarray', ref_symbols: 'np.ndarray') -> 'np.ndarray'`

Per-symbol error ``e_k = r_k - s_hat_k``.

Parameters
----------
rx_symbols : np.ndarray
    Complex received symbols. Not mutated.
ref_symbols : np.ndarray
    Ideal reference symbols of equal length (the decided or known-true
    constellation points).

Returns
-------
np.ndarray
    Complex error per symbol.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `rx_symbols` | `np.ndarray` | *required* |
| `ref_symbols` | `np.ndarray` | *required* |


**Returns:** `np.ndarray`



### `estimate_cfo(iq: 'Any', sample_rate: 'float', nfft: 'int | None' = None) -> 'float'`

Estimate a signal's carrier frequency offset from band center. OUR code.

Finds the dominant spectral component -- where the signal actually sits
relative to 0 Hz. This MEASURES the offset; it does NOT apply any
correction (correcting would change the data, and that's the user's call --
pass the result to frequency_shift / tune_to_baseband if you want to
correct). Returns the offset in Hz.

For a clean single-carrier signal this is just the FFT peak. For modulated
signals it estimates the spectral centroid of the strongest region. The
whole input is used: the power spectrum is averaged over consecutive
nfft-sample segments (default nfft: 8192, or the input length if shorter),
so a carrier that appears late in a capture is still found.

NOT for FSK. An FSK burst's strongest components are the mark/space tones
at +/-deviation_hz, so this returns roughly +/-deviation, NOT the carrier
offset -- and "correcting" with it moves the whole signal by a deviation,
which is worse than no correction. For FSK, threshold at the offset
directly instead: fsk_demod(iq, fs, threshold_hz="auto") uses the
amplitude-weighted mean of the instantaneous frequency, which IS the
offset when mark/space time is roughly balanced.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `nfft` | `int | None` | `None` |


**Returns:** `float`



### `estimate_cfo_ppm(cfo_hz: 'float', carrier_hz: 'float') -> 'float'`

Convert an absolute CFO (Hz) into carrier-relative ppm.

ppm is the device-comparable unit: it normalizes out the carrier so that the
*same crystal* reads the same ppm regardless of which channel it's tuned to.
The absolute ``cfo_hz`` is expected to come from the library's existing
``measure.estimate_cfo`` (kept separate so this module stays a thin, testable
unit-conversion rather than duplicating the estimator).

Parameters
----------
cfo_hz : float
    Absolute carrier-frequency offset (Hz), e.g. from ``estimate_cfo``.
carrier_hz : float
    Nominal carrier frequency (Hz).

Returns
-------
float
    Offset in parts-per-million of the carrier.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `cfo_hz` | `float` | *required* |
| `carrier_hz` | `float` | *required* |


**Returns:** `float`



### `estimate_fm_cfo(iq: 'Any', sample_rate: 'float', *, channel_bw_hz: 'float' = 200000.0, trim_hz: 'float | None' = None) -> 'float | None'`

Estimate a broadcast-FM capture's carrier frequency offset, in Hz.

Method: the phase discriminator's DC term. Under a constant carrier
offset df, ``angle(x[n] * conj(x[n-1]))`` picks up that same df at every
sample, while the program audio (the wanted FM message) averages to zero
over a long window. So the MEAN of the demodulated instantaneous frequency
IS the carrier offset. This is the fine, accurate estimator for FM, and is
distinct from ``estimate_cfo``: that one finds where energy sits in the
passband (a coarse, spread-out measurement for a wideband FM signal),
whereas this recovers the sub-kHz crystal offset a real receiver must
correct.

The capture is channelized (lowpass + decimate to the FM channel) before
discriminating, for exactly the reason ``fm_pilot_excess_db`` documents: a
discriminator fed the full capture bandwidth is dominated by out-of-channel
noise and adjacent stations, and the mean of that is meaningless. On the
channelized signal the mean is the offset.

Why NOT the 19 kHz pilot: with a differential discriminator a carrier
offset adds a DC term but does NOT move the pilot -- differentiation is
invariant to a constant frequency shift -- so the pilot's position carries
no CFO information (a tempting shortcut -- "just read the CFO off the
pilot" -- that does not work). The pilot's real role here is a presence gate: confirm a
station is actually there with ``fm_pilot_excess_db`` before trusting this
number, because the mean of noise is not a carrier offset.

Args:
    channel_bw_hz: FULL width of the FM channel in Hz (200 kHz for
        broadcast FM: ~100 kHz either side of the carrier) -- the same
        meaning as in ``channelize`` and ``capture_health``. Used for the
        minimum-rate check and to size the click trim; the channel filter
        itself is fixed for broadcast FM.
    trim_hz: discriminator "clicks" (phase wraps in deep fades / low SNR)
        are impulsive outliers that bias a plain mean. Samples whose
        demodulated frequency exceeds trim_hz in magnitude are dropped
        before averaging. Default 0.75 * channel_bw_hz keeps the full +/-75 kHz
        deviation swing while rejecting the near-+/-Nyquist click spikes.
        Pass 0 to disable trimming.

Returns the offset in Hz (positive = the signal sits above the tuned
center), or None when the capture is too short or the rate too low to
channelize to the FM channel.

OUR code.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `channel_bw_hz` | `float` | `200000.0` |
| `trim_hz` | `float | None` | `None` |


**Returns:** `float | None`



### `estimate_iq_imbalance(iq: 'np.ndarray') -> 'tuple[float, float]'`

Estimate I/Q gain/phase imbalance from second-order statistics.

For a proper (rotationally invariant) baseband signal the pseudo-covariance
``E[s^2]`` is zero. I/Q imbalance mixes in ``beta*conj(s)``, which makes
``E[r^2]`` nonzero; the ratio to the ordinary power ``E[|r|^2]`` recovers the
imbalance parameters.

.. warning::
    Valid only for **proper** modulations (``E[s^2] ~= 0``). Real hardware
    imbalance produces ``|c| << 1`` (an IRR of -25 dB corresponds to
    ``|c| ~= 0.1``); if ``|c| > 0.5`` the properness assumption has almost
    certainly failed (OOK, BPSK, a strong DC term, or a tone) and the
    returned numbers describe the modulation, not the device. A
    ``RuntimeWarning`` is emitted in that regime rather than silently
    returning garbage — measurement is still returned (the library never
    hides), but do not feed it to a classifier.

Parameters
----------
iq : np.ndarray
    Complex baseband. Should be roughly zero-mean; a DC term biases the
    pseudo-covariance, so remove DC first if present (the library's
    ``remove_dc`` does this). Not mutated.

Returns
-------
(gain_db, phase_deg) : tuple of float
    Estimated gain mismatch (dB) and phase mismatch (degrees). A balanced
    signal returns approximately (0.0, 0.0).

Notes
-----
Let ``c = E[r^2] / E[|r|^2]`` (normalized pseudo-covariance). Writing
``r = alpha*s + beta*conj(s)`` with proper ``s`` (``E[s^2]=0``)::

    E[|r|^2] = (|alpha|^2 + |beta|^2) * sigma^2
    E[r^2]   = 2 * alpha * beta * sigma^2
    => c     = 2*alpha*beta / (|alpha|^2 + |beta|^2)

The model also satisfies ``alpha = 1 - conj(beta)`` (from the definitions of
``alpha`` and ``beta``), which closes the system. A first-order guess
``beta ~ c/2`` is accurate only for gain-dominated imbalance; for
phase-dominated imbalance ``alpha`` is not real and the naive guess biases the
phase estimate. We therefore solve the fixed point::

    alpha = 1 - conj(beta)
    beta  = c * (|alpha|^2 + |beta|^2) / (2*alpha)

a few iterations of which converge for the small imbalances real hardware
exhibits. Then ``g*exp(-j*phi) = 2*alpha - 1`` recovers the parameters::

    gain_db = 20*log10(|2*alpha - 1|)
    phase   = -angle(2*alpha - 1)

Accuracy floor: this reads the signal's *own* residual ``E[s^2]`` as
imbalance. For finite random data ``E[s^2]`` is small but nonzero, setting a
sub-degree phase floor. Longer captures and pilot/known symbols reduce it;
for fingerprinting the floor is itself part of the (receiver-side) signature
to be controlled for.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `np.ndarray` | *required* |


**Returns:** `tuple[float, float]`



### `estimate_phase_noise_variance(iq: 'np.ndarray', reference: 'np.ndarray | None' = None) -> 'float'`

Estimate residual phase-error variance (a phase-noise proxy).

After the intended modulation and any bulk CFO are removed, what remains in
the phase is largely oscillator phase noise. Its variance is a compact,
device-linked summary. If a clean ``reference`` is supplied (e.g. the ideal
modulated signal in a closed-loop test), the phase error is measured against
it directly; otherwise the sample-to-sample phase increment variance is used,
which is insensitive to a constant residual CFO.

Parameters
----------
iq : np.ndarray
    Complex baseband (post-recovery). Not mutated.
reference : np.ndarray, optional
    Ideal signal of equal length. If given, variance of
    ``angle(iq * conj(reference))`` is returned.

Returns
-------
float
    Phase-error variance in rad^2. NaN when there is nothing to measure
    (no samples, or a single sample with no ``reference``).

Notes
-----
The differenced form removes a constant frequency offset (a linear phase
ramp differences to a constant, which the variance ignores), isolating the
random-walk component that phase noise contributes.

.. warning::
    The no-reference path measures the variance of ALL phase increments.
    On a still-modulated signal with phase/frequency content (FSK, PSK,
    GFSK) the modulation dominates that variance by orders of magnitude —
    an FSK deviation of a few kHz swamps a few-hundred-Hz linewidth. Use
    this either (a) against a ``reference`` in a closed-loop test, or
    (b) on the *residual* after demodulation/recovery has removed the
    intended modulation. On raw modulated captures it is a modulation
    feature, not a device feature.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `np.ndarray` | *required* |
| `reference` | `np.ndarray | None` | `None` |


**Returns:** `float`



### `estimate_symbol_rate(bits: 'Any', sample_rate: 'float', min_run: 'int' = 2) -> 'tuple[float, float]'`

Estimate samples-per-symbol from the run lengths in a sliced stream.

The shortest on/off run is (usually) one symbol period. OUR code. Returns
(samples_per_symbol, symbol_rate_hz).

Robustness: a single glitch sample (from noise or a demod transient at a
symbol boundary) creates a spurious 1-sample run that would fool a naive
"minimum run" estimate. So we DISCARD runs shorter than min_run, then take a
low percentile of what remains as the symbol period -- stable against a few
outliers while still finding the shortest real symbol. Raise min_run if your
capture is very noisy; lower it (to 1) only for pristine synthetic data.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `min_run` | `int` | `2` |


**Returns:** `tuple[float, float]`



### `evm_stats(errors: 'np.ndarray', ref_symbols: 'np.ndarray | None' = None, normalize: 'bool' = False) -> 'np.ndarray'`

Summarize the error cloud into a fixed feature vector.

Returns the moments described by :data:`EVM_FEATURE_NAMES`, in that order.
The higher moments (skew, kurtosis, I/Q correlation) are what separate a
receiver-noise-dominated cloud (Gaussian, symmetric, uncorrelated) from a
device-impairment-dominated one (structured, skewed, correlated).

.. note::
    For fingerprinting, weight the *shape* moments (skew, kurtosis,
    ``err_corr_iq``) over the *magnitude* features: ``evm_rms`` and
    ``evm_mean_mag`` scale directly with receiver noise, so at moderate SNR
    they are mostly a distance-to-antenna thermometer. A classifier fed the
    raw vector will happily learn the capture geometry from them unless
    SNR is controlled or the magnitude features are dropped/normalized.

Parameters
----------
errors : np.ndarray
    Complex per-symbol error from :func:`error_vector`. Not mutated.
ref_symbols : np.ndarray, optional
    Needed only if ``normalize=True``, to divide by the reference RMS.
normalize : bool, default False
    If True, scale the magnitude features by the reference RMS so EVM is
    expressed as a fraction (the conventional %EVM/100). Off by default to
    honor the no-hidden-normalization rule.

Returns
-------
np.ndarray
    Real-valued feature vector, length ``len(EVM_FEATURE_NAMES)``.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `errors` | `np.ndarray` | *required* |
| `ref_symbols` | `np.ndarray | None` | `None` |
| `normalize` | `bool` | `False` |


**Returns:** `np.ndarray`



### `fhss_detect_hops(iq: 'Any', sample_rate: 'float', nfft: 'int' = 256, overlap: 'float' = 0.5, center_freq: 'float' = 0.0) -> 'tuple[np.ndarray, np.ndarray]'`

Detect frequency hops: the dominant frequency per time slice. OUR code.

For an FHSS signal, computes a spectrogram and reports, for each time slice,
where the energy is -- i.e. which channel the hopper is in at that moment.
This TRACKS hops you can see; it does NOT decode the data or know the hop
sequence (out of scope). Pair it with core.spectrogram to SEE the hops.

Returns (times, hop_freqs) where hop_freqs[i] is the peak frequency (Hz,
offset by center_freq) during time slice times[i].


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `nfft` | `int` | `256` |
| `overlap` | `float` | `0.5` |
| `center_freq` | `float` | `0.0` |


**Returns:** `tuple[np.ndarray, np.ndarray]`



### `find_bursts(iq: 'Any', sample_rate: 'float | None' = None, threshold: 'float | None' = None, min_gap: 'int' = 0, min_len: 'int' = 1) -> 'list[tuple[int, int]]'`

Find where signal energy is present: burst start/stop indices. OUR code.

Thresholds the magnitude envelope and returns the spans where it's above the
threshold -- "where is the signal?" for packet/burst captures. The decoder
examples did this ad-hoc; this is the reusable version.

threshold: envelope level for "on". If None, uses the midpoint between the
           envelope's 1st percentile (the noise floor) and its peak. The
           floor is a low PERCENTILE, not the median, deliberately: the
           median is only the noise floor when the record is mostly noise.
           On a capture dominated by one long burst (a triggered packet
           capture), the median IS the signal level, and a median-based
           threshold lands above the signal and shreds one burst into
           fragments. The percentile floor handles both regimes, as long
           as at least ~1% of the record is signal-free. If your record
           has NO quiet samples at all, or bursts sit near the noise
           level, set threshold explicitly -- an automatic threshold is a
           convenience, not a measurement.
min_gap:   merge bursts separated by fewer than this many samples (bridges
           brief dropouts within one packet).
min_len:   discard bursts shorter than this (rejects noise blips).

Returns a list of (start, stop) sample-index pairs (stop exclusive). If
sample_rate is given, also accepts/returns nothing different -- indices are
always in samples (convert to time yourself: start/sample_rate).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float | None` | `None` |
| `threshold` | `float | None` | `None` |
| `min_gap` | `int` | `0` |
| `min_len` | `int` | `1` |


**Returns:** `list[tuple[int, int]]`



### `find_frames(bits: 'Any', sync: 'Any | None' = None, max_sync_errors: 'int' = 2) -> 'list[dict[str, Any]]'`

Find and validate frames in a recovered bit stream. OUR code.

Searches for the sync word (allowing up to max_sync_errors bit mismatches,
since recovered bits may have errors), then reads the length byte, payload,
and CRC after each match. Returns a list of dicts, one per frame found:

    {"payload": bytes, "crc_ok": bool, "bit_offset": int}

crc_ok tells you whether the payload survived intact -- the basis for an ACK.
Frames with a bad length read or running off the end of the buffer are
skipped. After a frame whose CRC VERIFIES, the scan steps past its whole
body so a sync-like pattern inside the payload is not reported again.
After a match whose CRC FAILS, the scan advances one bit: the match may
have been a near-miss on random bits with a plausible length byte, and the
real frame may begin inside the body it claimed. (Stepping past every
claimed body, as an earlier version did, lost 2% of real frames at the
default tolerance when preceded by noise.) A consequence: one corrupted
real frame can be reported more than once at nearby offsets, all with
crc_ok False -- consumers act on crc_ok, so this costs a duplicate NAK
at most.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `sync` | `Any | None` | `None` |
| `max_sync_errors` | `int` | `2` |


**Returns:** `list[dict[str, Any]]`



### `fingerprint_vector(iq: 'np.ndarray', sample_rate: 'float', carrier_hz: 'float', cfo_hz: 'float' = 0.0, rx_symbols: 'np.ndarray | None' = None, ref_symbols: 'np.ndarray | None' = None) -> 'tuple[np.ndarray, tuple[str, ...]]'`

Assemble the full fingerprint feature vector for one capture.

The impairment features (imbalance, CFO ppm, phase-noise variance) are always
computed from the IQ. The EVM/error-cloud block is included only when both
``rx_symbols`` and ``ref_symbols`` are supplied (i.e. the caller has run a
demod far enough to have synchronized symbols and their decisions); otherwise
those slots are filled with NaN so the vector length stays fixed.

Parameters
----------
iq : np.ndarray
    Complex baseband for this capture (ideally post-recovery). Not mutated.
sample_rate : float
    Sample rate (Hz). Accepted for a stable call signature and NOT used
    by any current feature: every estimator here is sample-rate-free
    (ratios of powers, a phase variance, a ppm conversion from
    ``cfo_hz``/``carrier_hz``). It is kept so that a rate-dependent
    feature can be added without changing every caller.
carrier_hz : float
    Nominal carrier (Hz), for the ppm conversion.
cfo_hz : float, default 0.0
    Absolute CFO from ``measure.estimate_cfo``, passed in rather than
    recomputed here (keeps this module a thin assembler). 0 if unknown.
rx_symbols, ref_symbols : np.ndarray, optional
    Synchronized received symbols and their ideal references, for the EVM
    block. If either is None, EVM features are NaN.

Returns
-------
(vector, names) : tuple[np.ndarray, tuple[str, ...]]
    ``vector`` is float64 of length ``len(FEATURE_NAMES)``; ``names`` is
    :data:`FEATURE_NAMES`.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `np.ndarray` | *required* |
| `sample_rate` | `float` | *required* |
| `carrier_hz` | `float` | *required* |
| `cfo_hz` | `float` | `0.0` |
| `rx_symbols` | `np.ndarray | None` | `None` |
| `ref_symbols` | `np.ndarray | None` | `None` |


**Returns:** `tuple[np.ndarray, tuple[str, ...]]`



### `fir_apply(iq: 'Any', taps: 'Any') -> 'np.ndarray'`

Apply an FIR filter to a signal by direct convolution. OUR code.

Equivalent to ``scipy.signal.lfilter(taps, [1.0], iq)`` but implemented
here as a full convolution (then truncated to the input length) so the
filtering operation is the library's own. Works on real or complex input;
complex IQ is filtered as a whole (numpy.convolve handles complex).

Returns an array the same length as ``iq`` (the causal 'full' convolution
truncated to the first len(iq) samples -- matching lfilter's output).

Delay: NOT compensated. This is the causal filter, so a linear-phase FIR
delays the signal by (len(taps) - 1) / 2 samples and the last that many
samples of the response fall off the end. Use ``fir_apply_centered`` for
output time-aligned with the input. (Two functions rather than a flag,
because the causal form is the one a streaming chain can reproduce:
``StreamingFIR`` matches this function, not the centered one.)


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `taps` | `Any` | *required* |


**Returns:** `np.ndarray`



### `fir_apply_centered(iq: 'Any', taps: 'Any') -> 'np.ndarray'`

Apply an FIR with the group delay removed (zero-phase alignment).

A linear-phase FIR of length L delays the signal by (L-1)/2 samples. For
analysis where you want the output time-aligned with the input, this
returns the centered part of the convolution, trimming the delay.

The output always has exactly len(iq) samples. (numpy's mode="same"
returns max(len(iq), len(taps)) samples, so an input shorter than the
filter would come back longer than it went in.)


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `taps` | `Any` | *required* |


**Returns:** `np.ndarray`



### `fm_demod(iq: 'Any', sample_rate: 'float | None' = None, deviation_hz: 'float | None' = None) -> 'np.ndarray'`

Demodulate frequency modulation via the phase discriminator. OUR code.

FM carries the message in instantaneous frequency, so demod IS the
instantaneous frequency (see instantaneous_frequency). Returns a real array.

If deviation_hz and sample_rate are both given, the output is scaled by the
peak deviation to give roughly normalized audio (a tone deviation_hz off
center reads 1.0); with neither it returns raw radians/sample. Giving one
without the other is an error: the deviation is in Hz, so it cannot scale
a rad/sample output, and an earlier version silently returned rad/sample
in that case -- the caller then had audio ~1e5 times too quiet and no
indication why.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float | None` | `None` |
| `deviation_hz` | `float | None` | `None` |


**Returns:** `np.ndarray`



### `fm_modulate(message: 'Any', sample_rate: 'float', deviation_hz: 'float') -> 'np.ndarray'`

FM-modulate a real message into IQ. Inverse of fm_demod. OUR code.

Frequency modulation encodes the message in the carrier's instantaneous
frequency: the IQ phase is the running integral of the message, scaled by
the deviation. fm_demod recovers it by differentiating the phase.

message:      real-valued message, expected roughly in [-1, 1].
sample_rate:  sample rate in Hz.
deviation_hz: peak frequency deviation (must match the demod's deviation_hz).

Returns unit-magnitude complex64 IQ (FM is constant-envelope).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `message` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `deviation_hz` | `float` | *required* |


**Returns:** `np.ndarray`



### `fm_pilot_excess_db(iq: 'Any', sample_rate: 'float', pilot_hz: 'float' = 19000.0, nfft: 'int' = 16384) -> 'float | None'`

How far the 19 kHz stereo pilot stands above the demodulated noise
floor, in dB. The decisive "is this an FM broadcast station" check.

The channel-power test in ``capture_health`` answers "is there energy
here"; this answers the sharper question "is that energy a broadcast FM
station". Nearly every FM broadcast transmits a 19 kHz pilot at ~9% of
deviation, and the FM noise floor rises with frequency (the noise
triangle), so a pilot standing above its own neighborhood is essentially
impossible to produce from noise. Use it in gain searches and capture
validation when the target is known to be broadcast FM; skip it for
narrowband FM (NOAA weather etc.), which has no pilot.

Works directly on baseband IQ: channelizes to the FM channel first,
then demodulates (phase discriminator) and compares the PSD at pilot_hz
against the median PSD in the surrounding 15-23 kHz region, pilot bins
excluded. The channel filter is not optional: a discriminator fed the
full capture bandwidth is corrupted by out-of-channel noise and adjacent
stations, and on real wide captures (e.g. 8 Msps) the pilot all but
disappears from its output -- a real, by-ear-verified broadcast capture
measured +1.8 dB unfiltered and +20 dB channelized.

Returns dB (positive = pilot present; > ~6 dB is a confident yes), or
None when the capture is too short (< 4 * nfft demodulated samples) or
the rate is too low to see the pilot.

OUR code.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `pilot_hz` | `float` | `19000.0` |
| `nfft` | `int` | `16384` |


**Returns:** `float | None`



### `fm_stereo_decode(composite: 'Any', sample_rate: 'float', pilot_hz: 'float' = 19000.0, audio_bw_hz: 'float' = 15000.0, pilot_bw_hz: 'float' = 1000.0) -> 'tuple[np.ndarray, np.ndarray]'`

Recover left/right audio from a demodulated FM stereo composite. OUR code.

The input is the MPX baseband -- the real output of ``fm_demod`` at the
composite rate (>= ~120 kHz so the 38 kHz subcarrier survives), BEFORE
de-emphasis and audio resampling. Broadcast FM stereo carries:

    composite = (L+R)  +  (L-R)*sin(2*w_p*t)  +  pilot*sin(w_p*t)  [+ RDS]

where w_p is the 19 kHz pilot. (L+R) is the mono sum at baseband (0-15
kHz); (L-R) is a DSB-SC subcarrier centered at 38 kHz -- exactly twice the
pilot, and phase-locked to it, which is the whole point of transmitting
the pilot. The phase relationship is fixed by the broadcast standard
(47 CFR 73.322, ITU-R BS.450): the subcarrier crosses zero going positive
at every zero crossing of the pilot, i.e. sin(2wt) against sin(wt).
Decoding:

  1. Bandpass the pilot at 19 kHz.
  2. Double its phase to synthesize a UNIT-amplitude 38 kHz reference
     locked to the subcarrier -- from the pilot's analytic phase, not by
     squaring (squaring leaves the amplitude and a DC term to clean up).
     Phase-locking is what makes the coherent detection below work; a
     free-running 38 kHz oscillator would drift and scramble L-R.
  3. Coherent-detect the subcarrier: multiply the composite by the 38 kHz
     reference and lowpass to the audio band. 2 * <mpx * sin(2wt)>
     recovers (L-R).
  4. Lowpass the composite directly for (L+R).
  5. Matrix: L = ((L+R) + (L-R)) / 2, R = ((L+R) - (L-R)) / 2.

Returns (left, right), each real, same length and rate as ``composite``.
The absolute scale matches ``fm_demod``'s (both are unnormalized); feed
each channel through ``deemphasis`` and resample to the WAV rate exactly
as the mono path does, then normalize on write.

De-emphasis is deliberately NOT applied here: it is a separate, opt-in
stage (like everywhere else in this library), and applying it before the
matrix would be wrong -- the subcarrier must be detected first.

If the pilot is weak or absent (a mono broadcast, NBFM, or noise), the
recovered (L-R) is just noise and L ~ R ~ mono; check
``fm_pilot_excess_db`` first when you need to know whether stereo is
actually present rather than decoding unconditionally.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `composite` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `pilot_hz` | `float` | `19000.0` |
| `audio_bw_hz` | `float` | `15000.0` |
| `pilot_bw_hz` | `float` | `1000.0` |


**Returns:** `tuple[np.ndarray, np.ndarray]`



### `frequency_response(filt: 'Any', sample_rate: 'float', n: 'int' = 1024) -> 'FrequencyResponse'`

Response of FIR taps (1-D) or IIR second-order sections ((n, 6)).

For checking a design before using it: where the passband ends, how far
down the stopband is, how much the delay varies across the band.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `filt` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `n` | `int` | `1024` |


**Returns:** `FrequencyResponse`



### `frequency_shift(iq: 'Any', sample_rate: 'float', shift_hz: 'float') -> 'np.ndarray'`

Shift a complex signal up (positive) or down (negative) in frequency.

Multiplies by exp(j*2*pi*shift*t). To bring a signal at offset f to
baseband (0 Hz), pass shift_hz = -f.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `shift_hz` | `float` | *required* |


**Returns:** `np.ndarray`



### `from_db(db: 'Any', *, power: 'bool' = True) -> 'np.ndarray'`

Inverse of to_db: dB back to a linear value.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `db` | `Any` | *required* |
| `power` | `bool` | `True` |


**Returns:** `np.ndarray`



### `fsk_demod(iq: 'Any', sample_rate: 'float', threshold_hz: 'float | str | None' = 0.0, smooth_samples: 'int' = 0, channel_bw_hz: 'float | None' = None) -> 'np.ndarray'`

Demodulate 2-level frequency-shift keying. OUR code.

FSK encodes bits as two frequencies (a "mark" and a "space"). Demod is the
instantaneous frequency, then a threshold: above threshold_hz -> 1, below
-> 0. With the default threshold 0, it splits on the sign of the frequency
deviation (correct when the two tones straddle the center frequency, which
is the common case after tuning to baseband).

threshold_hz: the mark/space decision frequency. Two real radios never
    share an oscillator, so a carrier frequency offset (crystal ppm --
    easily +/-10-20 kHz at 433 MHz between two SDRs) shifts BOTH tones and
    biases the fixed 0 Hz split. Pass None (the library's spelling of
    "decide it from the data", as in ook_slice / find_bursts; the string
    "auto" is accepted as a synonym) to threshold at the
    amplitude^2-weighted mean of the instantaneous frequency instead: with
    roughly balanced mark/space time (any frame with an alternating
    preamble qualifies) that mean IS the offset, so the split self-centers.
    The weighting means silence around a burst contributes ~nothing.
    NOTE: do not use estimate_cfo for this -- it finds the strongest
    spectral tone, which for FSK is +/-deviation, not the offset.
smooth_samples: if > 1, moving-average the instantaneous frequency over
    this many samples before slicing (a cheap matched-filter stand-in;
    ~samples_per_symbol/2 is a good value). The raw per-sample frequency
    is noisy, and this is the difference between decoding and not at
    moderate SNR. Off by default -- the per-sample output stays exact.
channel_bw_hz: if given, lowpass the IQ to +/- channel_bw_hz/2 before
    the discriminator. The discriminator sees all the noise in the
    sample rate otherwise, and smoothing its output cannot undo that.
    Use the signal's Carson bandwidth, 2*(deviation + symbol_rate/2).
    Measured against noncoherent-FSK theory at 8 samples/symbol with
    smooth_samples=8 (tests/test_ber_theory.py): about 6 dB worse
    without the filter (BER 6e-3 at 14 dB Eb/N0, theory 2e-6), on theory
    with it (BER 1.8e-4 at 12 dB, theory 1.8e-4).

Returns a uint8 per-sample bit stream (length len(iq)-1); feed to the
timing helpers (sample_symbols for hardware captures with unknown delay,
or estimate_symbol_rate / slice_to_symbols) to get symbols. Covers
GFSK/MSK well enough for typical ISM-band sensors and pagers.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `threshold_hz` | `float | str | None` | `0.0` |
| `smooth_samples` | `int` | `0` |
| `channel_bw_hz` | `float | None` | `None` |


**Returns:** `np.ndarray`



### `fsk_demod_nlevel(iq: 'Any', sample_rate: 'float', n_levels: 'int' = 4, thresholds: 'Any | None' = None, smooth_samples: 'int' = 0, channel_bw_hz: 'float | None' = None) -> 'np.ndarray'`

Demodulate N-level FSK (4-FSK, etc.) and CPFSK. OUR code.

Generalizes 2-FSK: instead of a single 0-threshold on instantaneous
frequency, it slices the frequency into n_levels bands. Used by 4-FSK
(DMR, P25, some pagers). CPFSK recovers the same way -- the continuous
phase is a transmit-side property; the receiver still reads instantaneous
frequency.

thresholds: explicit frequency band centers (Hz); when given they define
    the level count and n_levels is ignored. If None, the centers are
    the means of n_levels clusters of the instantaneous frequency (1-D
    k-means), so noise excursions do not stretch them as an evenly
    spread range would.
smooth_samples: if > 1, moving-average the instantaneous frequency over
    this many samples before slicing -- the same cheap matched-filter
    stand-in fsk_demod offers for the 2-level case, and it matters MORE
    here: N-level slicing packs the decision bands closer together, so the
    per-sample discriminator noise that a 2-level sign test shrugs off
    will scatter symbols across adjacent bands. ~samples_per_symbol/2 is a
    good value. When None thresholds are used, the band centers are
    computed from the SMOOTHED frequency too, so the bands match what
    is being sliced. Off by default -- the per-sample output stays exact.
channel_bw_hz: lowpass the IQ to +/- channel_bw_hz/2 first, as in
    fsk_demod (Carson: 2*(max deviation + symbol_rate/2)).

Returns per-sample symbol indices 0..n_levels-1.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `n_levels` | `int` | `4` |
| `thresholds` | `Any | None` | `None` |
| `smooth_samples` | `int` | `0` |
| `channel_bw_hz` | `float | None` | `None` |


**Returns:** `np.ndarray`



### `fsk_modulate(bits: 'Any', sample_rate: 'float', samples_per_symbol: 'int', deviation_hz: 'float', pad_symbols: 'int' = 0) -> 'np.ndarray'`

Binary FSK: bit selects one of two frequencies. Inverse of fsk_demod.

Bit 1 -> +deviation_hz, bit 0 -> -deviation_hz, encoded as a continuous-phase
frequency shift (CPFSK -- the phase is integrated so there are no jumps,
which keeps the spectrum clean). fsk_demod recovers bits from the
instantaneous frequency's sign.

bits:               sequence of 0/1.
sample_rate:        sample rate in Hz.
samples_per_symbol: samples per bit.
deviation_hz:       frequency shift magnitude (match the demod's threshold).
pad_symbols:        symbols of silence appended to EACH end of the burst
                    (default 0: exact legacy output). The first/last
                    symbols of an unpadded burst sit flush against the
                    buffer edges, where instantaneous-frequency and filter
                    edge effects corrupt them -- a loopback at zero delay
                    hides this; any real capture (arbitrary delay, burst
                    embedded in noise) exposes it. Use >= 4 for anything
                    leaving a same-buffer loopback.

Returns complex64 IQ, unit magnitude within the burst (FSK is
constant-envelope); the pad regions are silence.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `deviation_hz` | `float` | *required* |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `fsk_modulate_nlevel(symbols: 'Any', sample_rate: 'float', samples_per_symbol: 'int', deviations_hz: 'Any', pad_symbols: 'int' = 0) -> 'np.ndarray'`

M-FSK (continuous phase): symbol index k -> frequency deviations_hz[k].
Inverse of fsk_demod_nlevel with thresholds=deviations_hz. 4-FSK as in
DMR/P25 is deviations_hz=(-3d, -d, d, 3d).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `deviations_hz` | `Any` | *required* |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `gaussian_taps(sps: 'int', bt: 'float' = 0.5, span_symbols: 'int' = 4) -> 'np.ndarray'`

Gaussian pulse-shaping filter for GFSK/GMSK, unit DC gain.

bt: the 3 dB bandwidth times the symbol period (GSM 0.3, Bluetooth 0.5).
The taps sum to 1, so a long run of equal bits reaches the full
deviation. Odd length, centred.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `sps` | `int` | *required* |
| `bt` | `float` | `0.5` |
| `span_symbols` | `int` | `4` |


**Returns:** `np.ndarray`



### `get_window(window: 'str | np.ndarray | None', n: 'int') -> 'np.ndarray'`

Window vector of length n by name. sdr_dsp's own small set (hann,
hamming, blackman, boxcar/rect), matching what psd()/spectrogram() use.
Public so examples and callers don't reach for the underscore alias.

Deliberately numpy-based rather than scipy.signal.get_window: these use
the symmetric np.* windows the spectral functions are calibrated against,
not scipy's periodic default, so a window pulled from here matches the
one psd() applies internally.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `window` | `str | np.ndarray | None` | *required* |
| `n` | `int` | *required* |


**Returns:** `np.ndarray`



### `gfsk_modulate(bits: 'Any', sample_rate: 'float', samples_per_symbol: 'int', deviation_hz: 'float', bt: 'float' = 0.5, span_symbols: 'int' = 4, pad_symbols: 'int' = 0) -> 'np.ndarray'`

Gaussian FSK: the +/-1 bit stream is smoothed by a Gaussian pulse
before frequency modulation, which narrows the spectrum (Bluetooth:
BT 0.5, h 0.32; many ISM sensors and pagers similar). Bit 1 -> +dev.
bt: bandwidth-time product of the Gaussian (smaller = narrower spectrum,
more ISI). fsk_demod demodulates it (use channel_bw_hz and
smooth_samples, as for FSK).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `deviation_hz` | `float` | *required* |
| `bt` | `float` | `0.5` |
| `span_symbols` | `int` | `4` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `hackrf_gain_model(lna_steps: 'Sequence[int]' = (0, 8, 16, 24, 32, 40), vga_steps: 'Sequence[int]' = (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62), *, use_amp: 'bool' = True) -> 'GainModel'`

The HackRF One: LNA + optional +14 dB amp (frontend) and VGA (level).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `lna_steps` | `Sequence[int]` | `(0, 8, 16, 24, 32, 40)` |
| `vga_steps` | `Sequence[int]` | `(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62)` |
| `use_amp` | `bool` | `True` |


**Returns:** `GainModel`



### `hamming74_decode(bits: 'Any') -> 'FECResult'`

Decode Hamming(7,4) blocks, correcting one error per block. Two or
more errors in a block are miscorrected (as with any Hamming code).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |


**Returns:** `FECResult`



### `hamming74_encode(bits: 'Any') -> 'np.ndarray'`

Hamming(7,4): each 4 data bits -> 7 bits (data then 3 parity),
correcting any single bit error per block. len(bits) must be a multiple
of 4.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |


**Returns:** `np.ndarray`



### `iir_apply(iq: 'Any', sos: 'Any') -> 'np.ndarray'`

Apply an IIR (second-order sections) causally. Starts from rest.

The recursion is scipy's ``sosfilt``: a per-sample feedback loop is the
one filtering operation that numpy cannot vectorize, and a Python loop
would be ~1000x slower. ``StreamingIIR`` carries the same filter's state
across blocks. Complex IQ is filtered as a whole (real coefficients).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sos` | `Any` | *required* |


**Returns:** `np.ndarray`



### `iir_apply_zero_phase(iq: 'Any', sos: 'Any') -> 'np.ndarray'`

Apply an IIR forward and backward: zero phase, squared magnitude.

The phase distortion of the forward pass is undone by the backward
pass, so nothing is delayed or smeared in time, and the magnitude
response is applied twice (a -3 dB cutoff becomes -6 dB, stopband
attenuation doubles in dB). Needs the whole record: for analysis, not
for streaming.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sos` | `Any` | *required* |


**Returns:** `np.ndarray`



### `instantaneous_frequency(iq: 'Any', sample_rate: 'float | None' = None) -> 'np.ndarray'`

The instantaneous frequency of a complex signal. OUR code.

Computed by the phase discriminator: the phase change between consecutive
samples, angle(x[n] * conj(x[n-1])). This is THE primitive under FM and FSK
demodulation, exposed so both build on it (and so you can analyze frequency
directly -- Doppler, drift, chirps).

Returns radians/sample, or Hz if sample_rate is given. Output length is
len(iq) - 1 (one difference per adjacent pair).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float | None` | `None` |


**Returns:** `np.ndarray`



### `instantaneous_phase(iq: 'Any', unwrap: 'bool' = True) -> 'np.ndarray'`

The phase angle of each complex sample. OUR code.

Returns the per-sample phase in radians. With unwrap=True the 2*pi jumps are
removed so the phase is continuous (useful for seeing accumulated phase /
measuring frequency as its slope).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `unwrap` | `bool` | `True` |


**Returns:** `np.ndarray`



### `interpolate(iq: 'Any', factor: 'int', half_len: 'int' = 10, compensate_delay: 'bool' = True) -> 'np.ndarray'`

Upsample by ``factor`` with interpolation filtering. OUR code.

Delay: compensated by default -- output sample m * factor is input
sample m. With compensate_delay=False the output is the causal filter's,
later by half_len input samples (see resample_poly).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `factor` | `int` | *required* |
| `half_len` | `int` | `10` |
| `compensate_delay` | `bool` | `True` |


**Returns:** `np.ndarray`



### `iq_image_ratio(iq: 'np.ndarray') -> 'float'`

Rotation-invariant I/Q-imbalance magnitude: ``|E[r^2]| / E[|r|^2]``.

Unlike the separate ``(gain_db, phase_deg)`` from
:func:`estimate_iq_imbalance`, this scalar is invariant to an unknown bulk
carrier phase rotation (a rotation by ``theta`` multiplies ``E[r^2]`` by
``exp(2j*theta)`` but leaves its magnitude unchanged). That makes it the
receiver-robust imbalance fingerprint: it depends on the transmitter's
image-rejection, not on where the receiver happened to sample the carrier
phase. Prefer this feature for classification; keep the split gain/phase for
diagnostics where the absolute axis orientation is known.

.. warning::
    This statistic assumes a **proper** modulation (``E[s^2] ~= 0``:
    QPSK, M-PSK for M>2, square QAM, GFSK). On an improper modulation it
    measures the *modulation*, not the device: a perfect, unimpaired OOK
    or BPSK signal reads ~1.0 (the maximum) because the signal's own
    pseudo-covariance is nonzero by construction. Gate on modulation
    class before trusting this as a fingerprint feature.

Parameters
----------
iq : np.ndarray
    Complex baseband (roughly zero-mean). Not mutated.

Returns
-------
float
    Non-negative image ratio. ~0 for a balanced signal; grows with imbalance.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `np.ndarray` | *required* |


**Returns:** `float`



### `lfsr_sequence(length: 'int', taps: 'Any' = (7, 4), seed: 'Any' = None) -> 'np.ndarray'`

Maximal-length (PN) bit sequence from a Fibonacci LFSR.

taps: the polynomial's exponents, e.g. (7, 4) for x^7 + x^4 + 1 (the
802.11 scrambler, period 127). seed: the m register bits, most recent
first (default all ones). Each output bit is the XOR of the register
bits at the tap delays, and is shifted in.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `length` | `int` | *required* |
| `taps` | `Any` | `(7, 4)` |
| `seed` | `Any` | `None` |


**Returns:** `np.ndarray`



### `lms_equalize(symbols: 'Any', training: 'Any | None' = None, num_taps: 'int' = 11, mu: 'float' = 0.05, constellation: 'Any' = 'qpsk') -> 'EqualizerResult'`

Normalized-LMS decision-feedback-free linear equalizer. OUR code.

training: known transmitted symbols for the START of the stream (in the
    constellation's unit-power scale). The equalizer adapts toward them,
    then toward its own nearest-point decisions. Without training it is
    decision-directed from the first symbol, which works only when the
    eye is already open.
num_taps: odd is natural (the centre tap is the reference); span at
    least the channel's delay spread in symbols, with room to spare.
mu:       normalized step, 0 < mu < 2; 0.01-0.1 trades tracking speed
    for residual noise.
constellation: "bpsk", "qpsk", "8psk", "16qam" (Gray conventions as in
    the demods), or an array of points.
The input is scaled to unit rms first; the output is in the
constellation's unit-power scale, ready for the demod (qam16_demod with
normalize=True rescales by rms anyway).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `training` | `Any | None` | `None` |
| `num_taps` | `int` | `11` |
| `mu` | `float` | `0.05` |
| `constellation` | `Any` | `'qpsk'` |


**Returns:** `EqualizerResult`



### `make_device_impairments(seed: 'int') -> 'DeviceImpairments'`

Draw a random-but-fixed impairment set — one repeatable virtual device.

The distributions are deliberately in *realistic* ranges (small imbalances,
mild compression, modest ppm offsets) so synthesized devices resemble real
hardware spread rather than exaggerated toy values.

Parameters
----------
seed : int
    Device identity. Same seed -> identical device, every time.

Returns
-------
DeviceImpairments


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `seed` | `int` | *required* |


**Returns:** `DeviceImpairments`



### `manchester_decode(bits: 'Any', convention: 'str' = 'ieee', offset: 'int | None' = None) -> 'ManchesterResult'`

Decode Manchester chips (``bits`` holds the chips, 2 per data bit).

offset: which chip starts a bit pair. None tries both and keeps the one
with fewer invalid pairs: a chip stream sampled from the air usually
does not start on a bit boundary, and only the right pairing has a
transition in every pair.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `convention` | `str` | `'ieee'` |
| `offset` | `int | None` | `None` |


**Returns:** `ManchesterResult`



### `manchester_encode(bits: 'Any', convention: 'str' = 'ieee') -> 'np.ndarray'`

Two chips per bit. convention "ieee" (802.3): 0 -> 1,0 and 1 -> 0,1
(a rising mid-bit edge is a 1). "thomas" (G. E. Thomas): the opposite.
Returns uint8 chips, twice as many as bits.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `convention` | `str` | `'ieee'` |


**Returns:** `np.ndarray`



### `matched_filter(signal: 'Any', template: 'Any') -> 'np.ndarray'`

Correlate a known template against a signal. OUR code.

Returns the correlation magnitude; its peak marks where the template best
aligns with the signal.

NOTE: np.correlate already conjugates its second argument for complex
input, so the template is passed directly -- conjugating it ourselves would
double-conjugate and destroy the match. (Matched filtering for complex
baseband is correlation with the conjugated template, which is exactly what
np.correlate computes.)


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `signal` | `Any` | *required* |
| `template` | `Any` | *required* |


**Returns:** `np.ndarray`



### `msk_modulate(bits: 'Any', sample_rate: 'float', samples_per_symbol: 'int', pad_symbols: 'int' = 0) -> 'np.ndarray'`

Minimum-shift keying: continuous-phase FSK with modulation index 0.5
(deviation = symbol_rate / 4), the narrowest orthogonal FSK, and
constant envelope. Equivalent to fsk_modulate with deviation_hz =
sample_rate / (4 * samples_per_symbol); GMSK is gfsk_modulate with that
deviation and bt=0.3 (GSM).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `nask_modulate(symbols: 'Any', samples_per_symbol: 'int', levels: 'Any' = (0.0, 0.3333333333333333, 0.6666666666666666, 1.0), pad_symbols: 'int' = 0) -> 'np.ndarray'`

M-ASK: symbol index k (0..M-1) -> amplitude levels[k]. Inverse of
nask_slice (pass the same levels). The default is 4 evenly spaced
levels from off to full scale.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `levels` | `Any` | `(0.0, 0.3333333333333333, 0.6666666666666666, 1.0)` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `nask_slice(envelope: 'Any', n_levels: 'int' = 4, levels: 'Any | None' = None) -> 'np.ndarray'`

Slice an amplitude envelope into N levels (M-ASK). OUR code.

Generalizes 2-level OOK to N amplitude levels (4-ASK, 8-ASK). Returns a
per-sample symbol index in 0..n_levels-1.

levels: explicit amplitude centers; when given, they define the level
count and n_levels is ignored. If None, the centers are the means of
n_levels clusters of the envelope (1-D k-means), so they follow the
real levels, uniform or not, and noise peaks do not stretch them.
Earlier versions spread them evenly from min to max.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `envelope` | `Any` | *required* |
| `n_levels` | `int` | `4` |
| `levels` | `Any | None` | `None` |


**Returns:** `np.ndarray`



### `normalize(iq: 'Any', mode: 'str' = 'peak', target: 'float' = 1.0) -> 'np.ndarray'`

Rescale a signal's amplitude. EXPLICIT -- you choose if and how.

The library never normalizes silently; call this when you want it.

mode:
  "peak" : scale so max|x| == target (headroom-friendly; good before WAV
           output or display).
  "rms"  : scale so the RMS amplitude == target (good before a demod or
           detector that assumes a consistent level across captures).
  "none" : return unchanged (so a pipeline can be parameterized).
target: the desired peak or RMS level.

Returns a new array (does not modify the input). A zero/empty signal is
returned unchanged (nothing sensible to scale to).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `mode` | `str` | `'peak'` |
| `target` | `float` | `1.0` |


**Returns:** `np.ndarray`



### `notch(iq: 'Any', sample_rate: 'float', freq_hz: 'float', bandwidth_hz: 'float') -> 'np.ndarray'`

Remove a narrow interferer (a spur, a carrier, a hum line). OUR code.

Complex IQ: removes ONLY freq_hz (negative frequencies are distinct in
IQ), by shifting it to 0 Hz, applying a DC blocker
``y[n] = g*(x[n] - x[n-1]) + r*y[n-1]`` and shifting back. A real-tap
notch would also cut the mirror frequency -freq_hz, which in IQ is a
different, possibly wanted, signal.
Real input: a standard second-order notch (both +/- freq_hz, as a real
signal's spectrum is symmetric).

bandwidth_hz: the -3 dB width of the notch. Narrower = less of the
neighbouring signal lost, but a longer settling time (~sample_rate /
(pi * bandwidth_hz) samples) and a slower response to a drifting spur.

Causal (starts from rest), so the first few time constants still hold
the interferer.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `freq_hz` | `float` | *required* |
| `bandwidth_hz` | `float` | *required* |


**Returns:** `np.ndarray`



### `occupied_bandwidth(iq: 'Any', sample_rate: 'float', fraction: 'float' = 0.99, nfft: 'int' = 1024) -> 'float'`

Bandwidth containing ``fraction`` of the total power (e.g. 99%). OUR code.

The standard occupied-bandwidth definition: from the averaged PSD, the
frequency interval between the point where the cumulative power (low to
high frequency) reaches (1 - fraction)/2 of the total and the point where
it reaches 1 - (1 - fraction)/2. It is computed WHEREVER the signal sits in
the span -- a tone at +100 kHz has the bandwidth of a tone, not of a
200 kHz band around DC. (An earlier version integrated outward from 0 Hz,
which assumed the signal was centred and reported 203 kHz for that tone,
and 1.47 MHz for a 200 kHz FM station tuned off centre.)

Returns the bandwidth in Hz, quantized to the PSD's bin spacing
(sample_rate / nfft). Raises ValueError for fraction outside (0, 1].


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `fraction` | `float` | `0.99` |
| `nfft` | `int` | `1024` |


**Returns:** `float`



### `ook_envelope(iq: 'Any') -> 'np.ndarray'`

On-off-keying / ASK front end: the magnitude envelope. OUR code.

Returns |iq| (no DC block -- OOK threshold detection wants the absolute
level). Feed to ``ook_slice`` to recover bits.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |


**Returns:** `np.ndarray`



### `ook_modulate(bits: 'Any', samples_per_symbol: 'int', high: 'float' = 1.0, low: 'float' = 0.0, pad_symbols: 'int' = 0) -> 'np.ndarray'`

On-off keying: bit 1 -> carrier on, bit 0 -> off. Inverse of ook_slice.

The simplest digital modulation. Each bit becomes samples_per_symbol samples
at amplitude `high` (for 1) or `low` (for 0). ook_envelope + ook_slice
recover the bits by thresholding the magnitude.

bits:               sequence of 0/1.
samples_per_symbol: samples per bit.
pad_symbols:        symbols of silence appended to EACH end of the burst
                    (default 0: exact legacy output). The first/last
                    symbols of an unpadded burst sit flush against the
                    buffer edges, where instantaneous-frequency and filter
                    edge effects corrupt them -- a loopback at zero delay
                    hides this; any real capture (arbitrary delay, burst
                    embedded in noise) exposes it. Use >= 4 for anything
                    leaving a same-buffer loopback.

Returns complex64 baseband (real-valued amplitude, zero phase).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `high` | `float` | `1.0` |
| `low` | `float` | `0.0` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `ook_slice(envelope: 'Any', threshold: 'float | None' = None) -> 'np.ndarray'`

Threshold an OOK envelope into a 0/1 stream. OUR code.

threshold: level above which a sample is '1'. If None, the midpoint
between the means of the 'off' and 'on' clusters (2-level k-means on
the envelope). Earlier versions used the midpoint of the envelope's min
and max, which noise peaks drag upward: 4-6 dB worse than theory.
The automatic threshold assumes both levels occur in the input; on a
record that is all 'off' (noise only) it splits the noise in two, so
gate with find_bursts first, or pass threshold. Returns a uint8 array
of 0/1.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `envelope` | `Any` | *required* |
| `threshold` | `float | None` | `None` |


**Returns:** `np.ndarray`



### `peak_counts(iq: 'Any', full_scale: 'float' = 128.0) -> 'float'`

Peak per-component ADC utilization of a normalized capture, in counts.

Per component -- max(|I|, |Q|) -- because I and Q are separate converters
and each clips on its own; the complex magnitude can read above full
scale, which no converter can produce. ``full_scale`` matches the
loader's normalization (``load_iq`` divides int8 by 128).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `full_scale` | `float` | `128.0` |


**Returns:** `float`



### `pll(iq: 'Any', sample_rate: 'float', loop_bw: 'float' = 0.01, damping: 'float' = 0.707, initial_hz: 'float' = 0.0) -> 'PLLResult'`

Second-order phase-locked loop on a tone or residual carrier. OUR code.

Locks an NCO to the strongest tone near ``initial_hz`` and follows it:
an AM carrier, the FM stereo pilot (after filtering to it), a CW beacon,
a reference tone for clock measurement. The phase detector is the exact
angle of ``x * exp(-j*phase)``, so it works for any amplitude. For
modulated signals use carrier_recovery (its detectors ignore the data);
this loop expects an unmodulated carrier.

loop_bw, damping: as carrier_recovery (normalized to the sample rate).
Pull-in is about +/- 2*loop_bw*sample_rate around initial_hz; for a tone
further away start from estimate_cfo. Per-sample Python loop: ~1 s per
million samples.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `loop_bw` | `float` | `0.01` |
| `damping` | `float` | `0.707` |
| `initial_hz` | `float` | `0.0` |


**Returns:** `PLLResult`



### `power_dbfs(iq: 'Any') -> 'float'`

Mean power of a complex signal in dBFS (dB relative to |amp|=1).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |


**Returns:** `float`



### `power_dbm(iq: 'Any', cal_offset_db: 'float') -> 'float'`

Absolute power in dBm = power_dbfs(iq) + cal_offset_db. OUR code.

The one-off, stateless form: you supply the calibration offset directly.
For repeated work, or to keep the offset with the conditions it's valid for,
use a `Calibration` object instead.

The result is only meaningful if cal_offset_db came from a real measurement
of a known reference at the SAME gain/frequency as `iq`. Garbage offset in,
confidently-wrong dBm out -- there is no way for this function to check that,
so the responsibility is yours.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `cal_offset_db` | `float` | *required* |


**Returns:** `float`



### `psd(iq: 'Any', sample_rate: 'float', nfft: 'int' = 1024, window: 'str | np.ndarray | None' = 'hann', center_freq: 'float' = 0.0, scaling: 'str' = 'density', average: 'str' = 'mean') -> 'tuple[np.ndarray, np.ndarray]'`

Power spectral density of a complex signal via Welch averaging. OUR code.

Splits the signal into nfft-length frames, windows each, FFTs (numpy),
accumulates |X|^2, averages, and scales. Returns (freqs_hz, psd_db).

scaling:   "density" (default) -> dB relative to 1 (unit^2)/Hz: the
           averaged |FFT|^2 divided by sample_rate * sum(window^2). The
           level of a tone then depends on nfft and sample_rate (it is a
           density), which is right for comparing noise floors and for
           integrating power over a band.
           "dbfs" -> dB relative to full scale PER BIN: divided by
           sum(window)^2, so a full-scale complex tone (|x| = 1, the level
           a HackRF/RTL-SDR int8 sample of +/-127 lands on after /128)
           sitting on a bin reads 0 dBFS, independent of nfft and
           sample_rate. This is what a spectrum display wants. A tone
           between bins reads lower by the window's scalloping loss (up to
           1.4 dB for Hann).
average:   how the frames combine. "mean" (default): Welch, the
           estimate of the power spectrum. "max": peak hold, the
           highest level each bin reached in any frame (catches bursts
           and hoppers that a mean dilutes). "min": the quietest frame
           per bin (the noise floor under intermittent signals).
           "median": robust to a few loud frames. Only "mean" is an
           unbiased power estimate; max and min of noise sit above and
           below the true density by an amount that grows with the
           number of frames.
freqs_hz:  frequency axis centered on center_freq, fftshifted (low->high).
psd_db:    10*log10 of the averaged, scaled power spectrum.

Raises ValueError if the signal is shorter than one frame (len(iq) < nfft):
there is no full frame to transform. Pass a smaller nfft, or pad the signal
yourself if that is what you mean. (An earlier version silently returned a
flat -200 dB floor here, which made every downstream measurement --
occupied_bandwidth, snr_db -- confidently wrong on short inputs.)


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `nfft` | `int` | `1024` |
| `window` | `str | np.ndarray | None` | `'hann'` |
| `center_freq` | `float` | `0.0` |
| `scaling` | `str` | `'density'` |
| `average` | `str` | `'mean'` |


**Returns:** `tuple[np.ndarray, np.ndarray]`



### `psk8_demod(symbols: 'Any') -> 'DemodResult'`

Demodulate 8-PSK from recovered symbols. OUR code.

8-PSK carries 3 bits/symbol in eight phase points (45-degree spacing).
COHERENT: assumes carrier-aligned, symbol-timed input (recover first, as in
qpsk_demod). Higher-order PSK demands more SNR -- the eight points are
closer together -- so on an 8-bit SDR like the HackRF this needs a strong,
clean signal. Returns (bits, sector) where bits is uint8 (3 per symbol) and
sector is the chosen 0..7 phase sector.

Honest note: at 45-degree spacing, a small residual carrier error rotates
points across decision boundaries, so good carrier recovery matters more
here than for QPSK.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |


**Returns:** `DemodResult`



### `psk8_modulate(bits: 'Any', samples_per_symbol: 'int' = 1, pulse_shaping: 'bool' = False, beta: 'float' = 0.35, span_symbols: 'int' = 8, pad_symbols: 'int' = 0) -> 'np.ndarray'`

8-PSK: 3 Gray-coded bits per symbol, sector k at phase k*45 degrees.
Inverse of psk8_demod. len(bits) must be a multiple of 3.
Returns complex64, unit magnitude symbols.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | `1` |
| `pulse_shaping` | `bool` | `False` |
| `beta` | `float` | `0.35` |
| `span_symbols` | `int` | `8` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `pulse_shape(symbols: 'Any', sps: 'int', span_symbols: 'int' = 8, beta: 'float' = 0.35) -> 'np.ndarray'`

Upsample symbols and shape them with an RRC pulse. OUR code.

The standard transmit-side digital chain: take complex symbols (e.g. PSK
constellation points), upsample by sps, and convolve with a root-raised-cosine
pulse so the result is bandlimited and ISI-free when matched-filtered on
receive. Returns the shaped complex64 baseband signal.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `sps` | `int` | *required* |
| `span_symbols` | `int` | `8` |
| `beta` | `float` | `0.35` |


**Returns:** `np.ndarray`



### `qam16_demod(symbols: 'Any', normalize: 'bool' = True) -> 'DemodResult'`

Demodulate QAM-16 from recovered symbols. OUR code.

COHERENT and amplitude-sensitive: assumes carrier-aligned, symbol-timed
input AND a known amplitude scale (QAM decisions depend on absolute level,
unlike PSK). Recover first, then normalize:

    corr = carrier_recovery(iq, method="costas", order=4)
    syms = symbol_sync(corr, sps)
    bits, pts = qam16_demod(syms)   # normalize=True scales by RMS

The 16 points sit on a 4x4 grid at I,Q in {-3,-1,+1,+3} (scaled). Each axis
carries 2 Gray-coded bits. Returns (bits, points) -- 4 bits/symbol and the
chosen grid points (for plotting the constellation).

normalize=True scales the input so its RMS matches the standard grid; this
is the one place QAM needs an amplitude assumption, and it's explicit. Pass
normalize=False if you've already scaled the signal yourself.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `normalize` | `bool` | `True` |


**Returns:** `DemodResult`



### `qam16_modulate(bits: 'Any', samples_per_symbol: 'int' = 1, pulse_shaping: 'bool' = False, beta: 'float' = 0.35, span_symbols: 'int' = 8, pad_symbols: 'int' = 0) -> 'np.ndarray'`

16-QAM: 4 bits per symbol, 2 Gray-coded bits per axis (I first) on
levels {-3, -1, +1, +3}, scaled to unit average power (/sqrt(10)).
Inverse of qam16_demod. len(bits) must be a multiple of 4.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | `1` |
| `pulse_shaping` | `bool` | `False` |
| `beta` | `float` | `0.35` |
| `span_symbols` | `int` | `8` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `qpsk_demod(symbols: 'Any', gray: 'bool' = True) -> 'DemodResult'`

Demodulate QPSK from recovered symbols. OUR code.

QPSK carries 2 bits/symbol in four phase points (the four quadrants of the
complex plane). This is a COHERENT demod: it assumes the symbols are already
carrier-aligned and symbol-timed. For a raw capture, recover first:

    from sdr_dsp.core import carrier_recovery, symbol_sync
    corr = carrier_recovery(iq, method="costas", order=4)
    syms = symbol_sync(corr, sps)
    bits, _ = qpsk_demod(syms)

The library does NOT auto-recover -- you compose the recovery you want, so
nothing is hidden. Returns (bits, decisions) where bits is uint8 (2 per
symbol) and decisions are the constellation points chosen (for plotting).

gray=True uses Gray coding (adjacent quadrants differ by one bit), the
standard choice that minimizes bit errors.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `gray` | `bool` | `True` |


**Returns:** `DemodResult`



### `qpsk_modulate(bits: 'Any', samples_per_symbol: 'int' = 1, pulse_shaping: 'bool' = False, beta: 'float' = 0.35, span_symbols: 'int' = 8, gray: 'bool' = True, pad_symbols: 'int' = 0) -> 'np.ndarray'`

QPSK: 2 bits per symbol, Gray-coded quadrants. Inverse of qpsk_demod.

Pairs of bits map to the four points (1+1j, -1+1j, -1-1j, 1-1j)/sqrt(2) via
the same Gray convention qpsk_demod uses, so the round-trip is exact. The
bit count must be even (QPSK consumes bits in pairs); an odd count is a
ValueError rather than a silently dropped bit.

bits:               sequence of 0/1 (length must be even).
samples_per_symbol: samples per symbol.
pulse_shaping:      RRC-shape the symbols if True.
gray:               use Gray coding (match the demod).

Returns complex64 baseband.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | `1` |
| `pulse_shaping` | `bool` | `False` |
| `beta` | `float` | `0.35` |
| `span_symbols` | `int` | `8` |
| `gray` | `bool` | `True` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `remove_dc(iq: 'Any') -> 'np.ndarray'`

Remove the DC offset / LO leakage: subtract the complex mean. OUR code.

Direct-conversion SDRs leak their local oscillator into the band center,
producing a spurious spike at 0 Hz that isn't a real signal. Subtracting the
mean removes it. Returns complex64.

CAVEAT: the whole-record mean is only the DC offset when the record is
mostly noise. If a strong burst dominates the record (a triggered packet
capture), the burst's own mean contaminates the estimate and subtracting
it bends the signal. In that case estimate DC from a signal-free segment
and subtract that -- or better, capture offset-tuned (tune the hardware
100-200 kHz off-target and tune_to_baseband in software) so the LO spike
is never near your signal in the first place. See docs/DC_SPIKE.md.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |


**Returns:** `np.ndarray`



### `resample_fractional(iq: 'Any', ratio: 'float', antialias: 'bool' = True) -> 'np.ndarray'`

Resample by any real ratio (out rate = ratio * in rate). OUR code.

A cubic Lagrange (Farrow) interpolator evaluates the signal at
t_k = k / ratio input samples, so the ratio need not be rational with
small terms: 2.4 Msps -> 2.048 Msps is ratio 0.85333..., which
resample_poly would only manage as 128/150 with a 6,000-tap filter.

antialias: for ratio < 1, lowpass to 0.45 * ratio of the input rate
    first (a cubic interpolator alone rejects little, so a decimating
    call would alias). Turn off if the signal is already band-limited.
The cubic interpolator itself is accurate to ~-50 dB for content below
~1/8 of the sample rate and droops toward Nyquist: oversample the
input (resample_poly up by 2-4 first) when content reaches Nyquist.
Output sample 0 is input time 0.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `ratio` | `float` | *required* |
| `antialias` | `bool` | `True` |


**Returns:** `np.ndarray`



### `resample_poly(iq: 'Any', up: 'int', down: 'int', half_len: 'int' = 10, window: 'str' = 'hamming', compensate_delay: 'bool' = True) -> 'np.ndarray'`

Rational resample by up/down. OUR implementation (polyphase).

A rational resample is: insert (up-1) zeros between samples, lowpass at the
upsampled rate, keep every down-th sample. Doing it literally filters
``up`` times more samples than it keeps and multiplies mostly by zeros
(``_resample_poly_direct`` -- 300x slower than this at 24/125). The
polyphase form computes only the outputs that survive: every output sample
sits at one of ``up`` phases of the zero-stuffed grid, and at phase p only
the taps h[p], h[p+up], h[p+2*up], ... ever meet a non-zero input, so each
phase is an ordinary convolution of the INPUT with that short sub-filter,
evaluated at a stride of ``down``. The result is the same filter and the
same samples as the direct form (tested to 1e-12), at ``1/up`` of the work.

The anti-alias filter is designed by scipy (firwin, our implementation
rule); its group delay is compensated so output aligns with input, and the
output length is ceil(n * up / down), both matching
``scipy.signal.resample_poly`` (verified in tests).

up, down:  resampling ratio, as positive INTEGERS (reduced internally).
           A non-integer is an error, not rounded: resample_poly(x, 2.7, 1)
           once silently became a 2x resample. For an arbitrary ratio pick
           an integer pair (e.g. 27/10) or use decimate()/interpolate().
half_len:  controls filter length / quality.
compensate_delay: True (default) removes the anti-alias filter's group
           delay, so output sample m lines up with input time
           m * down / up. False gives the causal filter's output instead,
           as a real-time filter would produce it: the same samples, later
           by half_len * max(up, down) / up INPUT samples (for decimate by
           D that is half_len * D input samples, i.e. half_len output
           samples). The output length is the same either way, so with
           False the last part of the signal falls off the end.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `up` | `int` | *required* |
| `down` | `int` | *required* |
| `half_len` | `int` | `10` |
| `window` | `str` | `'hamming'` |
| `compensate_delay` | `bool` | `True` |


**Returns:** `np.ndarray`



### `rrc_taps(sps: 'int', span_symbols: 'int' = 8, beta: 'float' = 0.35) -> 'np.ndarray'`

Root-raised-cosine filter taps. OUR code.

sps:          samples per symbol (the upsampling factor).
span_symbols: how many symbols wide the pulse is (longer = sharper spectrum).
beta:         roll-off factor in [0, 1]; larger = more bandwidth, gentler.

Returns the normalized tap array. Used on BOTH ends: shape on transmit,
matched-filter with the same taps on receive (root * root = raised cosine,
the zero-ISI pulse).

The tap count is always odd, so there is a tap at t = 0 and shaped symbols
land on the sampling grid: sps * span_symbols + 1 taps, or one more when
sps * span_symbols is odd.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `sps` | `int` | *required* |
| `span_symbols` | `int` | `8` |
| `beta` | `float` | `0.35` |


**Returns:** `np.ndarray`



### `rtlsdr_gain_model(gain_steps: 'Sequence[float]' = (0.0, 0.9, 1.4, 2.7, 3.7, 7.7, 8.7, 12.5, 14.4, 15.7, 16.6, 19.7, 20.7, 22.9, 25.4, 28.0, 29.7, 32.8, 33.8, 36.4, 37.2, 38.6, 40.2, 42.1, 43.4, 43.9, 44.5, 48.0, 49.6)) -> 'GainModel'`

An RTL-SDR: a SINGLE tuner-gain knob, no separate level stage.

One frontend stage means stage 1 picks the SNR-best gain and stage 2 then
nudges that SAME knob for level -- the honest behavior for a radio that
cannot set SNR and level independently.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `gain_steps` | `Sequence[float]` | `(0.0, 0.9, 1.4, 2.7, 3.7, 7.7, 8.7, 12.5, 14.4, 15.7, 16.6, 19.7, 20.7, 22.9, 25.4, 28.0, 29.7, 32.8, 33.8, 36.4, 37.2, 38.6, 40.2, 42.1, 43.4, 43.9, 44.5, 48.0, 49.6)` |


**Returns:** `GainModel`



### `sample_symbols(bits: 'Any', samples_per_symbol: 'int', active: 'Any | None' = None) -> 'np.ndarray'`

Decimate an over-sampled 0/1 stream to symbols at the RIGHT phase. OUR code.

A per-sample bit stream (from fsk_demod / ook_slice) carries each symbol
samples_per_symbol times, but a real capture arrives with an arbitrary
delay -- so a fixed stride like bits[sps//2::sps] samples at an arbitrary
point in each symbol, sometimes right on the transitions. This estimates
the symbol phase FROM the stream itself: transitions can only occur at
symbol boundaries, so the circular mean of (transition_index mod sps) is
the boundary phase, and boundary + sps/2 is the symbol center.

Contrast with slice_to_symbols, which is run-length based: robust to
unknown phase but a single glitch sample inserts/deletes a bit and shifts
everything after it. This keeps the fixed-stride robustness (a glitch
corrupts one bit, not the alignment) while removing the phase assumption.
Use this one on hardware captures.

bits:               per-sample 0/1 stream (uint8).
samples_per_symbol: the (integer) oversampling factor.
active:             optional boolean mask, same length as bits (or 1 less,
                    e.g. from a len-1 instantaneous-frequency chain).
                    Transitions outside the mask are ignored when
                    estimating the phase -- pass envelope > threshold so
                    garbage flicker in silence between bursts doesn't
                    pollute the estimate.

Returns a uint8 array with one entry per symbol period.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `active` | `Any | None` | `None` |


**Returns:** `np.ndarray`



### `scramble(bits: 'Any', taps: 'Any' = (7, 4), seed: 'Any' = None) -> 'np.ndarray'`

Multiplicative (self-synchronizing) scrambler:
y[n] = x[n] XOR y[n - d1] XOR y[n - d2] ... The receiver's
``descramble`` needs no alignment: after m correct bits it is in step.
A channel bit error is multiplied (one error becomes 1 + len(taps)).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `taps` | `Any` | `(7, 4)` |
| `seed` | `Any` | `None` |


**Returns:** `np.ndarray`



### `search_gain(probe: 'Callable[..., Any]', *, lna_steps: 'Sequence[int]' = (0, 8, 16, 24, 32, 40), vga_steps: 'Sequence[int]' = (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62), use_amp: 'bool' = True, quality: 'Callable[[Any], float | None] | None' = None, target: 'tuple[float, float]' = (45.0, 110.0), clip: 'float' = 120.0, full_scale: 'float' = 128.0, max_level_probes: 'int' = 14, min_quality_db: 'float' = 3.0) -> 'dict[str, Any]'`

Find (lna, vga, amp) for a usable HackRF capture. Returns a result dict.

A thin wrapper over :func:`search_gain_model` with the HackRF gain model,
kept for the ``probe(lna, vga, amp)`` callers. The model assumes SNR
improves with amp and LNA gain but not VGA gain, which is right for the
HackRF in principle; on real hardware it has been checked on FM stations
at one location, not across bands or antennas. Args and semantics are
unchanged from before the GainModel refactor:

    probe:     ``probe(lna, vga, amp) -> iq`` (a short normalized capture).
    lna_steps, vga_steps: the hardware's legal gain values, in dB.
    use_amp:   whether the +14 dB front-end RF amp may be enabled.
    quality:   optional ``quality(iq) -> float | None`` (dB); when given,
               the front end is chosen by this score, not by level.
    target:    (lo, hi) peak-count window the level stage aims for.
    clip:      counts at/above which a probe is treated as clipping.
    full_scale: counts scale of a normalized full-scale sample.
    max_level_probes: probe budget for the level stage.
    min_quality_db: front-end scores below this count as "nothing detected".

Returns ``{lna, vga, amp, counts, quality_db, status, probes}`` with probes
a list of ``(lna, vga, amp, counts)`` -- the original shape.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `probe` | `Callable[..., Any]` | *required* |
| `lna_steps` | `Sequence[int]` | `(0, 8, 16, 24, 32, 40)` |
| `vga_steps` | `Sequence[int]` | `(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62)` |
| `use_amp` | `bool` | `True` |
| `quality` | `Callable[[Any], float | None] | None` | `None` |
| `target` | `tuple[float, float]` | `(45.0, 110.0)` |
| `clip` | `float` | `120.0` |
| `full_scale` | `float` | `128.0` |
| `max_level_probes` | `int` | `14` |
| `min_quality_db` | `float` | `3.0` |


**Returns:** `dict[str, Any]`



### `search_gain_model(probe: 'Callable[[dict[str, Any]], Any]', model: 'GainModel', *, quality: 'Callable[[Any], float | None] | None' = None, target: 'tuple[float, float]' = (45.0, 110.0), clip: 'float' = 120.0, full_scale: 'float' = 128.0, max_level_probes: 'int' = 14, min_quality_db: 'float' = 3.0) -> 'dict[str, Any]'`

Find gain settings for a usable capture on any radio. Returns a dict.

probe:   callable ``probe(settings: dict) -> iq`` returning a short
         normalized complex capture, where ``settings`` maps each stage's
         name to a legal value from its ``steps``.
model:   the radio's :class:`GainModel`.
quality: optional ``quality(iq) -> float | None`` scoring how much SIGNAL a
         probe holds, in dB. When given, the front end is chosen by this
         score, not by level.
target, clip, full_scale, max_level_probes, min_quality_db: as documented
         on :func:`search_gain`.

Returns ``{"settings", "counts", "quality_db", "status", "probes"}`` where
settings is the chosen ``{stage: value}``, status is "ok"|"too_weak"|
"clipping", and probes is every ``(settings, counts)`` taken.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `probe` | `Callable[[dict[str, Any]], Any]` | *required* |
| `model` | `GainModel` | *required* |
| `quality` | `Callable[[Any], float | None] | None` | `None` |
| `target` | `tuple[float, float]` | `(45.0, 110.0)` |
| `clip` | `float` | `120.0` |
| `full_scale` | `float` | `128.0` |
| `max_level_probes` | `int` | `14` |
| `min_quality_db` | `float` | `3.0` |


**Returns:** `dict[str, Any]`



### `slice_to_symbols(bits: 'Any', samples_per_symbol: 'float') -> 'np.ndarray'`

Collapse an over-sampled 0/1 stream into one bit per symbol. OUR code.

Given the samples-per-symbol, walk each run and emit its value repeated
round(run_length / spb) times. Returns a uint8 array of symbol bits.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `float` | *required* |


**Returns:** `np.ndarray`



### `snr_db(iq: 'Any', sample_rate: 'float', signal_band_hz: 'Any', nfft: 'int' = 1024) -> 'float'`

Estimate SNR by comparing in-band power to out-of-band (noise) power.

signal_band_hz: (low, high) frequency range (relative to center) holding
                the signal. Everything else in the spectrum is treated as
                noise, assumed white.

The result uses the same definition as ``add_noise``: total signal power
over total noise power across the whole sampled bandwidth. The noise
density is measured out of band; the signal power is the in-band power
less the noise lying under it. So ``snr_db(add_noise(x, s), ...)`` reads
about ``s`` when signal_band_hz covers the signal. Returns ``-inf`` when
the band holds no power above the noise floor. A coarse but useful
estimate: it is only as good as the white-noise assumption and the band
you give it.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `signal_band_hz` | `Any` | *required* |
| `nfft` | `int` | `1024` |


**Returns:** `float`



### `spectrogram(iq: 'Any', sample_rate: 'float', nfft: 'int' = 1024, overlap: 'float' = 0.5, window: 'str | np.ndarray | None' = 'hann', center_freq: 'float' = 0.0) -> 'tuple[np.ndarray, np.ndarray, np.ndarray]'`

Time-frequency spectrogram. OUR code (numpy FFT per frame).

Returns (freqs_hz, times_s, sxx_db) where sxx_db has shape
(n_frames, nfft): one spectrum row per hop.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `nfft` | `int` | `1024` |
| `overlap` | `float` | `0.5` |
| `window` | `str | np.ndarray | None` | `'hann'` |
| `center_freq` | `float` | `0.0` |


**Returns:** `tuple[np.ndarray, np.ndarray, np.ndarray]`



### `squelch(iq: 'Any', threshold_dbfs: 'float', time_constant: 'int' = 256, hysteresis_db: 'float' = 3.0, hang: 'int' = 0) -> 'SquelchResult'`

Gate a signal on its smoothed power. OUR code.

threshold_dbfs: open when the smoothed power rises above this (dBFS:
                a full-scale complex sinusoid, |x| = 1, is 0 dBFS).
time_constant:  samples of the one-pole power smoother. Longer = steadier
                decision on noisy power, slower to open (a squelch on
                FM audio usually wants ~10-50 ms).
hysteresis_db:  close only when the power falls this far BELOW the
                threshold, so a signal hovering at the threshold does
                not chatter open and shut.
hang:           samples to stay open after the power drops (bridges
                gaps between syllables or packets).
Whole-record and causal: the decision at sample n uses samples <= n.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `threshold_dbfs` | `float` | *required* |
| `time_constant` | `int` | `256` |
| `hysteresis_db` | `float` | `3.0` |
| `hang` | `int` | `0` |


**Returns:** `SquelchResult`



### `ssb_demod(iq: 'Any', sample_rate: 'float', sideband: 'str' = 'usb', bfo_hz: 'float' = 0.0) -> 'np.ndarray'`

Demodulate single-sideband (USB or LSB). OUR code.

SSB transmits one sideband of an AM signal with the carrier suppressed. In a
complex baseband capture the two sidebands are ALREADY separated: positive
frequencies are the upper sideband, negative frequencies the lower. So we
select a sideband by keeping only positive (USB) or only negative (LSB)
frequency content, then take the real part as audio.

(Note: simply conjugating and taking the real part does NOT work --
real(z) == real(conj(z)) -- so sideband selection must happen in the
frequency domain, which is what we do here.)

bfo_hz applies a beat-frequency-oscillator shift to fine-tune pitch, as a
real radio's BFO does (user-controlled).

Returns the real demodulated audio.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `sideband` | `str` | `'usb'` |
| `bfo_hz` | `float` | `0.0` |


**Returns:** `np.ndarray`



### `ssb_modulate(message: 'Any', sideband: 'str' = 'usb') -> 'np.ndarray'`

SSB-modulate a real message into IQ. Inverse of ssb_demod. OUR code.

Single-sideband keeps one sideband of the message's analytic signal and
suppresses the carrier and the other sideband. We build the analytic signal
(positive frequencies only) for USB; conjugate for LSB. ssb_demod recovers
the real message by selecting the matching sideband.

message:  real message.
sideband: "usb" (upper) or "lsb" (lower).

Returns complex64 IQ -- the single-sideband analytic signal.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `message` | `Any` | *required* |
| `sideband` | `str` | `'usb'` |


**Returns:** `np.ndarray`



### `symbol_sync(iq: 'Any', samples_per_symbol: 'float', method: 'str' = 'gardner', loop_bw: 'float' = 0.01, damping: 'float' = 0.707, diagnostics: 'bool' = False, csv_path: 'str | os.PathLike[str] | None' = None, lock_threshold: 'float | None' = None) -> 'np.ndarray | tuple[np.ndarray, LoopDiagnostics]'`

Recover symbol timing: pick the best sampling instant per symbol. OUR code.

Returns the symbol-spaced samples (one complex value per recovered symbol).
With diagnostics=True, returns (symbols, LoopDiagnostics) where the error is
the timing-error-detector output in samples and the estimate is the
fractional sampling offset (tau modulo the nominal sps; it drifts when the
loop is tracking a symbol-rate error, which is the loop doing its job).
`lock` / `locked` mean the loop has SETTLED: the rms timing correction it
applies per symbol, over a 20-symbol window, is below lock_threshold
samples (default sps/16 -- 0.5 sample at 8 sps, which the loop meets at
5 dB SNR while still decoding BPSK without error). Lock does not mean a
signal is present: a narrow loop on pure noise settles too. Establish
presence separately (capture_health, power detection).

method:
  "gardner"        : Gardner TED -- carrier-independent, needs ~2 sps.
  "early_late"     : early-late gate -- simple, intuitive.
  "mueller_muller" : Mueller & Muller -- 1 sps, decision-aided.
samples_per_symbol: nominal sps (from estimate_symbol_rate or known rate).
loop_bw, damping: normalized loop bandwidth (fraction of the symbol rate)
  and damping ratio of the second-order loop filter -- the same
  parametrization as carrier_recovery, so 0.01 means the same thing in
  both. The loop filter has a proportional path (phase) and an integral
  path (symbol-rate error), so a steady sps mismatch is tracked out, not
  carried as a standing error.

How the TED output is conditioned before it drives the loop:
  * normalized by the signal's mean power -- every TED here scales with
    |x|^2, so without this a strong input would overshoot and skip symbols;
  * scaled by the TED's nominal S-curve slope (TED_GAIN below, measured on
    RRC beta=0.35 pulses after a matched filter), so the error is in units
    of SAMPLES of timing offset and loop_bw is comparable across methods;
  * each correction clamped to +/- sps/4.

Measured pull-in -- the symbol-rate error acquired within a 400-symbol
burst in 10 of 10 random bit patterns (clean RRC BPSK, matched-filtered),
pinned by tests/test_sync.py:
                    loop_bw 0.01   0.02    0.05
    gardner           +/-0.5%    1.0%    2.0%
    mueller_muller    +/-0.5%    1.5%    3.0%
    early_late        +/-0.25%   0.5%    unstable -- keep it <= 0.02
Larger errors are acquired on SOME patterns (Gardner takes 1% at 0.01
about one burst in five); for a dependable lock either widen the loop or
hand it a better sps from estimate_symbol_rate. In 5 dB noise all three
lock on most bursts and cycle-slip on roughly one in ten.

Cost in AWGN, Gardner at 4 sps on RRC QPSK/BPSK (tests/test_ber_theory.py
pins the chain within 1 dB of theory): the loop's timing jitter costs
~0.2 dB of Eb/N0 against ideal sampling at loop_bw 0.01, ~0.05 dB at
0.002. Over 200k symbols, BPSK at 3 dB Eb/N0 slipped a symbol 4 times at
loop_bw 0.01 and never at 0.005; at 5 dB, and for QPSK at 3 dB, none.
So: a wide loop to acquire, a narrow one for long low-SNR streams.
early_late is the classic early-late gate; on random data its +/-T/4 taps
see uncancelled ISI from neighbouring symbols (high "self-noise"), so it
tracks the least and should be read as the teaching baseline. Gardner is
carrier-phase-independent (use it before carrier recovery); Mueller &
Muller is decision-directed (use it after, or on a clean constellation).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `samples_per_symbol` | `float` | *required* |
| `method` | `str` | `'gardner'` |
| `loop_bw` | `float` | `0.01` |
| `damping` | `float` | `0.707` |
| `diagnostics` | `bool` | `False` |
| `csv_path` | `str | os.PathLike[str] | None` | `None` |
| `lock_threshold` | `float | None` | `None` |


**Returns:** `np.ndarray | tuple[np.ndarray, LoopDiagnostics]`



### `to_db(x: 'Any', *, power: 'bool' = True, epsilon: 'float' = 1e-20) -> 'np.ndarray'`

Convert linear values to dB.

power=True  : x is a power quantity      -> 10*log10(x)
power=False : x is an amplitude/voltage  -> 20*log10(x)
epsilon floors the input so zeros don't produce -inf.
Negative and complex values are taken by magnitude (|x|): pass an FFT
bin or a complex sample straight in. (Until 2026-12-24 a complex input
was cast to float first, which silently dropped its imaginary part:
to_db(0.5j) read -200 dB.)


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `x` | `Any` | *required* |
| `power` | `bool` | `True` |
| `epsilon` | `float` | `1e-20` |


**Returns:** `np.ndarray`



### `tune_to_baseband(iq: 'Any', sample_rate: 'float', offset_hz: 'float') -> 'np.ndarray'`

Bring a signal sitting at +offset_hz down to 0 Hz (DC).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `offset_hz` | `float` | *required* |


**Returns:** `np.ndarray`



### `upsample(symbols: 'Any', sps: 'int') -> 'np.ndarray'`

Insert sps-1 zeros between symbols (zero-stuffing). OUR code.

The first step of pulse shaping: place each symbol on the output grid, then
filter to spread it into a pulse. Returns a complex64 array sps times longer.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `sps` | `int` | *required* |


**Returns:** `np.ndarray`



### `viterbi_decode(symbols: 'Any', polys: 'Any' = (121, 91), constraint_length: 'int' = 7, terminated: 'bool' = True) -> 'FECResult'`

Maximum-likelihood decoding of ``conv_encode``'s output.

symbols: hard bits (uint8/bool 0/1) or soft values (float: > 0 means a 1
is more likely, larger = surer -- e.g. bpsk_demod's soft output, or
received BPSK amplitudes). Soft decisions are worth ~2 dB over hard.
terminated: the encoder appended K-1 zero bits (they are removed).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `polys` | `Any` | `(121, 91)` |
| `constraint_length` | `int` | `7` |
| `terminated` | `bool` | `True` |


**Returns:** `FECResult`



### `whiten(bits: 'Any', taps: 'Any' = (7, 4), seed: 'Any' = None) -> 'np.ndarray'`

Additive scrambling: bits XOR lfsr_sequence. Applying it twice with
the same taps and seed restores the bits. Both ends must start the LFSR
at the same point (a frame boundary).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `taps` | `Any` | `(7, 4)` |
| `seed` | `Any` | `None` |


**Returns:** `np.ndarray`



---

## core.demod — demodulators

Recover bits/audio/symbols from IQ.

Import: `import sdr_dsp.core.demod`

### Classes

### class `DemodResult`

Hard bits plus the soft information behind them.

bits: uint8 array of 0/1, k bits per symbol for a 2^k-ary scheme.
soft: per-symbol decision information; its meaning depends on the demod
      (bpsk/dbpsk: the real-axis statistic, float64; qpsk/qam16: the
      chosen constellation points, complex64; psk8: the sector index,
      uint8; dqpsk: the differential angle, float64). Confidence,
      constellation plots and EVM all start from here.


**Attributes:**

- `bits`: `ForwardRef('np.ndarray')`
- `soft`: `ForwardRef('np.ndarray')`



### Functions

### `am_demod(iq: 'Any', dc_block: 'bool' = True) -> 'np.ndarray'`

Demodulate amplitude modulation: the envelope (magnitude). OUR code.

Returns the real envelope |iq|. With dc_block, the mean (carrier DC) is
removed so the output swings around zero like audio.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `dc_block` | `bool` | `True` |


**Returns:** `np.ndarray`



### `bpsk_demod(iq: 'Any', normalize_phase: 'bool' = True) -> 'DemodResult'`

Demodulate binary phase-shift keying (coherent-ish). OUR code.

BPSK encodes bits as 0 or pi phase. With the carrier already at baseband and
roughly phase-aligned, the sign of the real part recovers the bits. This is
a SIMPLE demod: it assumes the signal is already carrier-aligned (no Costas
loop / carrier recovery). For captures with a residual carrier offset,
correct it first (see estimate_cfo / frequency_shift) -- the library does
not auto-recover the carrier.

normalize_phase: remove a CONSTANT phase offset first, by rotating by
-angle(mean(iq**2))/2. Squaring removes the data, so this works on any
bit pattern, but it cannot tell theta from theta + pi: an offset beyond
+/-90 degrees comes out inverted (all bits flipped). Resolve that with a
known preamble or use DBPSK. It does nothing for a frequency offset.

Returns DemodResult(bits, soft): bits uint8 (0/1), soft the real-part
decision statistic (useful for confidence / plotting a constellation).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `normalize_phase` | `bool` | `True` |


**Returns:** `DemodResult`



### `cw_decode(bits: 'Any', samples_per_symbol: 'float') -> 'str'`

Decode Morse (CW) from a sliced on/off stream. OUR code.

CW is on-off keying at audio rates: a "dit" is one unit on, a "dah" is three
units on, with one-unit gaps inside a character, three-unit gaps between
characters, and seven-unit gaps between words. Given a 0/1 stream and the
unit length (samples_per_symbol = one dit), this groups the on/off runs into
dits/dahs and gaps, then looks up the characters.

Front end: get the on/off stream from ook_envelope + ook_slice on a
tone-filtered capture, and estimate samples_per_symbol from the shortest
"on" run (one dit). Returns the decoded text string.

Honest note: CW timing is famously loose (hand-keyed sending varies), so the
unit estimate and the dit/dah threshold may need tuning on real signals.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `float` | *required* |


**Returns:** `str`



### `dbpsk_demod(symbols: 'Any') -> 'DemodResult'`

Demodulate differential BPSK. OUR code.

Differential PSK encodes bits in phase CHANGES between consecutive symbols,
not absolute phase. That's the whole point: it needs NO carrier recovery,
because a constant phase offset cancels when you compare adjacent symbols.
This makes it robust and a good fit for block processing.

Takes symbol-spaced samples (one per symbol -- use symbol_sync first if you
have oversampled data). A bit is 0 if the phase barely changed, 1 if it
flipped by ~pi. Returns (bits, soft) where soft is the real part of the
differential product (sign gives the bit, magnitude gives confidence).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |


**Returns:** `DemodResult`



### `deemphasis(audio: 'Any', sample_rate: 'float', tau_us: 'float' = 75.0) -> 'np.ndarray'`

Single-pole de-emphasis filter for broadcast FM audio. OUR code.

Broadcast FM pre-emphasizes high frequencies before transmission; the
receiver must de-emphasize them back with a one-pole lowpass whose corner
is 1/(2*pi*tau). See deemphasis_coefficients for the discretization.
tau_us: time constant (75 us in the Americas/Korea, 50 us elsewhere).

Returns float64 audio the same length as the input. Stateless (zero
initial conditions); StreamingDeemphasis carries the filter state across
blocks.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `audio` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `tau_us` | `float` | `75.0` |


**Returns:** `np.ndarray`



### `dqpsk_demod(symbols: 'Any') -> 'DemodResult'`

Demodulate differential QPSK. OUR code.

The QPSK analogue of DBPSK: 2 bits per symbol encoded in the phase CHANGE
(one of four ~90-degree steps), so it also needs no carrier recovery. Takes
symbol-spaced samples; returns (bits, phase_diffs) where bits is a uint8
array (2 per symbol, MSB first) and phase_diffs are the raw differential
angles for inspection.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |


**Returns:** `DemodResult`



### `dsb_sc_demod(iq: 'Any', sample_rate: 'float', bfo_hz: 'float' = 0.0) -> 'np.ndarray'`

Demodulate double-sideband suppressed-carrier (DSB-SC). OUR code.

DSB-SC is AM with the carrier removed -- both sidebands, no carrier spike.
With the carrier suppressed there's no envelope to follow, so recovery needs
a coherent reference. For a complex baseband capture centered on the
(suppressed) carrier, the real part IS the message (the two sidebands beat
back together). A bfo_hz shift fine-tunes if the center is slightly off.

This is the conceptual midpoint between AM (carrier present, envelope) and
SSB (one sideband): DSB-SC keeps both sidebands but drops the carrier.
Returns the real demodulated message.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `bfo_hz` | `float` | `0.0` |


**Returns:** `np.ndarray`



### `dsss_despread(iq: 'Any', code: 'Any', samples_per_chip: 'int' = 1) -> 'np.ndarray'`

Despread a DSSS signal using a KNOWN spreading code. OUR code.

Multiplies the signal by the (time-aligned) spreading code and integrates
over each code period to recover the underlying data symbols. This is the
correlation-with-known-code approach -- it works because the code correlates
with itself and averages noise/interference down.

code: the spreading sequence (e.g. a PN sequence), as +/-1 or complex chips.
samples_per_chip: how many signal samples per code chip (if oversampled).

Returns the despread data symbols (one per full code period). You must
provide the code and rough alignment -- the library does not search for an
unknown code (that's out of scope). For alignment search, slide the code
with core.correlate and pick the peak.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `code` | `Any` | *required* |
| `samples_per_chip` | `int` | `1` |


**Returns:** `np.ndarray`



### `edges(bits: 'Any') -> 'tuple[np.ndarray, np.ndarray, np.ndarray]'`

Indices where a 0/1 stream transitions, and the run lengths. OUR code.

Returns (transition_indices, run_lengths, run_values): the sample index of
each transition, how many samples each run lasted, and whether that run was
0 or 1. The building block for recovering symbol timing from a sliced
on/off stream.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |


**Returns:** `tuple[np.ndarray, np.ndarray, np.ndarray]`



### `estimate_symbol_rate(bits: 'Any', sample_rate: 'float', min_run: 'int' = 2) -> 'tuple[float, float]'`

Estimate samples-per-symbol from the run lengths in a sliced stream.

The shortest on/off run is (usually) one symbol period. OUR code. Returns
(samples_per_symbol, symbol_rate_hz).

Robustness: a single glitch sample (from noise or a demod transient at a
symbol boundary) creates a spurious 1-sample run that would fool a naive
"minimum run" estimate. So we DISCARD runs shorter than min_run, then take a
low percentile of what remains as the symbol period -- stable against a few
outliers while still finding the shortest real symbol. Raise min_run if your
capture is very noisy; lower it (to 1) only for pristine synthetic data.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `min_run` | `int` | `2` |


**Returns:** `tuple[float, float]`



### `fhss_detect_hops(iq: 'Any', sample_rate: 'float', nfft: 'int' = 256, overlap: 'float' = 0.5, center_freq: 'float' = 0.0) -> 'tuple[np.ndarray, np.ndarray]'`

Detect frequency hops: the dominant frequency per time slice. OUR code.

For an FHSS signal, computes a spectrogram and reports, for each time slice,
where the energy is -- i.e. which channel the hopper is in at that moment.
This TRACKS hops you can see; it does NOT decode the data or know the hop
sequence (out of scope). Pair it with core.spectrogram to SEE the hops.

Returns (times, hop_freqs) where hop_freqs[i] is the peak frequency (Hz,
offset by center_freq) during time slice times[i].


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `nfft` | `int` | `256` |
| `overlap` | `float` | `0.5` |
| `center_freq` | `float` | `0.0` |


**Returns:** `tuple[np.ndarray, np.ndarray]`



### `fm_demod(iq: 'Any', sample_rate: 'float | None' = None, deviation_hz: 'float | None' = None) -> 'np.ndarray'`

Demodulate frequency modulation via the phase discriminator. OUR code.

FM carries the message in instantaneous frequency, so demod IS the
instantaneous frequency (see instantaneous_frequency). Returns a real array.

If deviation_hz and sample_rate are both given, the output is scaled by the
peak deviation to give roughly normalized audio (a tone deviation_hz off
center reads 1.0); with neither it returns raw radians/sample. Giving one
without the other is an error: the deviation is in Hz, so it cannot scale
a rad/sample output, and an earlier version silently returned rad/sample
in that case -- the caller then had audio ~1e5 times too quiet and no
indication why.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float | None` | `None` |
| `deviation_hz` | `float | None` | `None` |


**Returns:** `np.ndarray`



### `fm_stereo_decode(composite: 'Any', sample_rate: 'float', pilot_hz: 'float' = 19000.0, audio_bw_hz: 'float' = 15000.0, pilot_bw_hz: 'float' = 1000.0) -> 'tuple[np.ndarray, np.ndarray]'`

Recover left/right audio from a demodulated FM stereo composite. OUR code.

The input is the MPX baseband -- the real output of ``fm_demod`` at the
composite rate (>= ~120 kHz so the 38 kHz subcarrier survives), BEFORE
de-emphasis and audio resampling. Broadcast FM stereo carries:

    composite = (L+R)  +  (L-R)*sin(2*w_p*t)  +  pilot*sin(w_p*t)  [+ RDS]

where w_p is the 19 kHz pilot. (L+R) is the mono sum at baseband (0-15
kHz); (L-R) is a DSB-SC subcarrier centered at 38 kHz -- exactly twice the
pilot, and phase-locked to it, which is the whole point of transmitting
the pilot. The phase relationship is fixed by the broadcast standard
(47 CFR 73.322, ITU-R BS.450): the subcarrier crosses zero going positive
at every zero crossing of the pilot, i.e. sin(2wt) against sin(wt).
Decoding:

  1. Bandpass the pilot at 19 kHz.
  2. Double its phase to synthesize a UNIT-amplitude 38 kHz reference
     locked to the subcarrier -- from the pilot's analytic phase, not by
     squaring (squaring leaves the amplitude and a DC term to clean up).
     Phase-locking is what makes the coherent detection below work; a
     free-running 38 kHz oscillator would drift and scramble L-R.
  3. Coherent-detect the subcarrier: multiply the composite by the 38 kHz
     reference and lowpass to the audio band. 2 * <mpx * sin(2wt)>
     recovers (L-R).
  4. Lowpass the composite directly for (L+R).
  5. Matrix: L = ((L+R) + (L-R)) / 2, R = ((L+R) - (L-R)) / 2.

Returns (left, right), each real, same length and rate as ``composite``.
The absolute scale matches ``fm_demod``'s (both are unnormalized); feed
each channel through ``deemphasis`` and resample to the WAV rate exactly
as the mono path does, then normalize on write.

De-emphasis is deliberately NOT applied here: it is a separate, opt-in
stage (like everywhere else in this library), and applying it before the
matrix would be wrong -- the subcarrier must be detected first.

If the pilot is weak or absent (a mono broadcast, NBFM, or noise), the
recovered (L-R) is just noise and L ~ R ~ mono; check
``fm_pilot_excess_db`` first when you need to know whether stereo is
actually present rather than decoding unconditionally.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `composite` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `pilot_hz` | `float` | `19000.0` |
| `audio_bw_hz` | `float` | `15000.0` |
| `pilot_bw_hz` | `float` | `1000.0` |


**Returns:** `tuple[np.ndarray, np.ndarray]`



### `fsk_demod(iq: 'Any', sample_rate: 'float', threshold_hz: 'float | str | None' = 0.0, smooth_samples: 'int' = 0, channel_bw_hz: 'float | None' = None) -> 'np.ndarray'`

Demodulate 2-level frequency-shift keying. OUR code.

FSK encodes bits as two frequencies (a "mark" and a "space"). Demod is the
instantaneous frequency, then a threshold: above threshold_hz -> 1, below
-> 0. With the default threshold 0, it splits on the sign of the frequency
deviation (correct when the two tones straddle the center frequency, which
is the common case after tuning to baseband).

threshold_hz: the mark/space decision frequency. Two real radios never
    share an oscillator, so a carrier frequency offset (crystal ppm --
    easily +/-10-20 kHz at 433 MHz between two SDRs) shifts BOTH tones and
    biases the fixed 0 Hz split. Pass None (the library's spelling of
    "decide it from the data", as in ook_slice / find_bursts; the string
    "auto" is accepted as a synonym) to threshold at the
    amplitude^2-weighted mean of the instantaneous frequency instead: with
    roughly balanced mark/space time (any frame with an alternating
    preamble qualifies) that mean IS the offset, so the split self-centers.
    The weighting means silence around a burst contributes ~nothing.
    NOTE: do not use estimate_cfo for this -- it finds the strongest
    spectral tone, which for FSK is +/-deviation, not the offset.
smooth_samples: if > 1, moving-average the instantaneous frequency over
    this many samples before slicing (a cheap matched-filter stand-in;
    ~samples_per_symbol/2 is a good value). The raw per-sample frequency
    is noisy, and this is the difference between decoding and not at
    moderate SNR. Off by default -- the per-sample output stays exact.
channel_bw_hz: if given, lowpass the IQ to +/- channel_bw_hz/2 before
    the discriminator. The discriminator sees all the noise in the
    sample rate otherwise, and smoothing its output cannot undo that.
    Use the signal's Carson bandwidth, 2*(deviation + symbol_rate/2).
    Measured against noncoherent-FSK theory at 8 samples/symbol with
    smooth_samples=8 (tests/test_ber_theory.py): about 6 dB worse
    without the filter (BER 6e-3 at 14 dB Eb/N0, theory 2e-6), on theory
    with it (BER 1.8e-4 at 12 dB, theory 1.8e-4).

Returns a uint8 per-sample bit stream (length len(iq)-1); feed to the
timing helpers (sample_symbols for hardware captures with unknown delay,
or estimate_symbol_rate / slice_to_symbols) to get symbols. Covers
GFSK/MSK well enough for typical ISM-band sensors and pagers.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `threshold_hz` | `float | str | None` | `0.0` |
| `smooth_samples` | `int` | `0` |
| `channel_bw_hz` | `float | None` | `None` |


**Returns:** `np.ndarray`



### `fsk_demod_nlevel(iq: 'Any', sample_rate: 'float', n_levels: 'int' = 4, thresholds: 'Any | None' = None, smooth_samples: 'int' = 0, channel_bw_hz: 'float | None' = None) -> 'np.ndarray'`

Demodulate N-level FSK (4-FSK, etc.) and CPFSK. OUR code.

Generalizes 2-FSK: instead of a single 0-threshold on instantaneous
frequency, it slices the frequency into n_levels bands. Used by 4-FSK
(DMR, P25, some pagers). CPFSK recovers the same way -- the continuous
phase is a transmit-side property; the receiver still reads instantaneous
frequency.

thresholds: explicit frequency band centers (Hz); when given they define
    the level count and n_levels is ignored. If None, the centers are
    the means of n_levels clusters of the instantaneous frequency (1-D
    k-means), so noise excursions do not stretch them as an evenly
    spread range would.
smooth_samples: if > 1, moving-average the instantaneous frequency over
    this many samples before slicing -- the same cheap matched-filter
    stand-in fsk_demod offers for the 2-level case, and it matters MORE
    here: N-level slicing packs the decision bands closer together, so the
    per-sample discriminator noise that a 2-level sign test shrugs off
    will scatter symbols across adjacent bands. ~samples_per_symbol/2 is a
    good value. When None thresholds are used, the band centers are
    computed from the SMOOTHED frequency too, so the bands match what
    is being sliced. Off by default -- the per-sample output stays exact.
channel_bw_hz: lowpass the IQ to +/- channel_bw_hz/2 first, as in
    fsk_demod (Carson: 2*(max deviation + symbol_rate/2)).

Returns per-sample symbol indices 0..n_levels-1.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `n_levels` | `int` | `4` |
| `thresholds` | `Any | None` | `None` |
| `smooth_samples` | `int` | `0` |
| `channel_bw_hz` | `float | None` | `None` |


**Returns:** `np.ndarray`



### `instantaneous_frequency(iq: 'Any', sample_rate: 'float | None' = None) -> 'np.ndarray'`

The instantaneous frequency of a complex signal. OUR code.

Computed by the phase discriminator: the phase change between consecutive
samples, angle(x[n] * conj(x[n-1])). This is THE primitive under FM and FSK
demodulation, exposed so both build on it (and so you can analyze frequency
directly -- Doppler, drift, chirps).

Returns radians/sample, or Hz if sample_rate is given. Output length is
len(iq) - 1 (one difference per adjacent pair).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float | None` | `None` |


**Returns:** `np.ndarray`



### `instantaneous_phase(iq: 'Any', unwrap: 'bool' = True) -> 'np.ndarray'`

The phase angle of each complex sample. OUR code.

Returns the per-sample phase in radians. With unwrap=True the 2*pi jumps are
removed so the phase is continuous (useful for seeing accumulated phase /
measuring frequency as its slope).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `unwrap` | `bool` | `True` |


**Returns:** `np.ndarray`



### `nask_slice(envelope: 'Any', n_levels: 'int' = 4, levels: 'Any | None' = None) -> 'np.ndarray'`

Slice an amplitude envelope into N levels (M-ASK). OUR code.

Generalizes 2-level OOK to N amplitude levels (4-ASK, 8-ASK). Returns a
per-sample symbol index in 0..n_levels-1.

levels: explicit amplitude centers; when given, they define the level
count and n_levels is ignored. If None, the centers are the means of
n_levels clusters of the envelope (1-D k-means), so they follow the
real levels, uniform or not, and noise peaks do not stretch them.
Earlier versions spread them evenly from min to max.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `envelope` | `Any` | *required* |
| `n_levels` | `int` | `4` |
| `levels` | `Any | None` | `None` |


**Returns:** `np.ndarray`



### `ook_envelope(iq: 'Any') -> 'np.ndarray'`

On-off-keying / ASK front end: the magnitude envelope. OUR code.

Returns |iq| (no DC block -- OOK threshold detection wants the absolute
level). Feed to ``ook_slice`` to recover bits.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |


**Returns:** `np.ndarray`



### `ook_slice(envelope: 'Any', threshold: 'float | None' = None) -> 'np.ndarray'`

Threshold an OOK envelope into a 0/1 stream. OUR code.

threshold: level above which a sample is '1'. If None, the midpoint
between the means of the 'off' and 'on' clusters (2-level k-means on
the envelope). Earlier versions used the midpoint of the envelope's min
and max, which noise peaks drag upward: 4-6 dB worse than theory.
The automatic threshold assumes both levels occur in the input; on a
record that is all 'off' (noise only) it splits the noise in two, so
gate with find_bursts first, or pass threshold. Returns a uint8 array
of 0/1.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `envelope` | `Any` | *required* |
| `threshold` | `float | None` | `None` |


**Returns:** `np.ndarray`



### `psk8_demod(symbols: 'Any') -> 'DemodResult'`

Demodulate 8-PSK from recovered symbols. OUR code.

8-PSK carries 3 bits/symbol in eight phase points (45-degree spacing).
COHERENT: assumes carrier-aligned, symbol-timed input (recover first, as in
qpsk_demod). Higher-order PSK demands more SNR -- the eight points are
closer together -- so on an 8-bit SDR like the HackRF this needs a strong,
clean signal. Returns (bits, sector) where bits is uint8 (3 per symbol) and
sector is the chosen 0..7 phase sector.

Honest note: at 45-degree spacing, a small residual carrier error rotates
points across decision boundaries, so good carrier recovery matters more
here than for QPSK.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |


**Returns:** `DemodResult`



### `qam16_demod(symbols: 'Any', normalize: 'bool' = True) -> 'DemodResult'`

Demodulate QAM-16 from recovered symbols. OUR code.

COHERENT and amplitude-sensitive: assumes carrier-aligned, symbol-timed
input AND a known amplitude scale (QAM decisions depend on absolute level,
unlike PSK). Recover first, then normalize:

    corr = carrier_recovery(iq, method="costas", order=4)
    syms = symbol_sync(corr, sps)
    bits, pts = qam16_demod(syms)   # normalize=True scales by RMS

The 16 points sit on a 4x4 grid at I,Q in {-3,-1,+1,+3} (scaled). Each axis
carries 2 Gray-coded bits. Returns (bits, points) -- 4 bits/symbol and the
chosen grid points (for plotting the constellation).

normalize=True scales the input so its RMS matches the standard grid; this
is the one place QAM needs an amplitude assumption, and it's explicit. Pass
normalize=False if you've already scaled the signal yourself.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `normalize` | `bool` | `True` |


**Returns:** `DemodResult`



### `qpsk_demod(symbols: 'Any', gray: 'bool' = True) -> 'DemodResult'`

Demodulate QPSK from recovered symbols. OUR code.

QPSK carries 2 bits/symbol in four phase points (the four quadrants of the
complex plane). This is a COHERENT demod: it assumes the symbols are already
carrier-aligned and symbol-timed. For a raw capture, recover first:

    from sdr_dsp.core import carrier_recovery, symbol_sync
    corr = carrier_recovery(iq, method="costas", order=4)
    syms = symbol_sync(corr, sps)
    bits, _ = qpsk_demod(syms)

The library does NOT auto-recover -- you compose the recovery you want, so
nothing is hidden. Returns (bits, decisions) where bits is uint8 (2 per
symbol) and decisions are the constellation points chosen (for plotting).

gray=True uses Gray coding (adjacent quadrants differ by one bit), the
standard choice that minimizes bit errors.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `gray` | `bool` | `True` |


**Returns:** `DemodResult`



### `sample_symbols(bits: 'Any', samples_per_symbol: 'int', active: 'Any | None' = None) -> 'np.ndarray'`

Decimate an over-sampled 0/1 stream to symbols at the RIGHT phase. OUR code.

A per-sample bit stream (from fsk_demod / ook_slice) carries each symbol
samples_per_symbol times, but a real capture arrives with an arbitrary
delay -- so a fixed stride like bits[sps//2::sps] samples at an arbitrary
point in each symbol, sometimes right on the transitions. This estimates
the symbol phase FROM the stream itself: transitions can only occur at
symbol boundaries, so the circular mean of (transition_index mod sps) is
the boundary phase, and boundary + sps/2 is the symbol center.

Contrast with slice_to_symbols, which is run-length based: robust to
unknown phase but a single glitch sample inserts/deletes a bit and shifts
everything after it. This keeps the fixed-stride robustness (a glitch
corrupts one bit, not the alignment) while removing the phase assumption.
Use this one on hardware captures.

bits:               per-sample 0/1 stream (uint8).
samples_per_symbol: the (integer) oversampling factor.
active:             optional boolean mask, same length as bits (or 1 less,
                    e.g. from a len-1 instantaneous-frequency chain).
                    Transitions outside the mask are ignored when
                    estimating the phase -- pass envelope > threshold so
                    garbage flicker in silence between bursts doesn't
                    pollute the estimate.

Returns a uint8 array with one entry per symbol period.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `active` | `Any | None` | `None` |


**Returns:** `np.ndarray`



### `slice_to_symbols(bits: 'Any', samples_per_symbol: 'float') -> 'np.ndarray'`

Collapse an over-sampled 0/1 stream into one bit per symbol. OUR code.

Given the samples-per-symbol, walk each run and emit its value repeated
round(run_length / spb) times. Returns a uint8 array of symbol bits.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `float` | *required* |


**Returns:** `np.ndarray`



### `ssb_demod(iq: 'Any', sample_rate: 'float', sideband: 'str' = 'usb', bfo_hz: 'float' = 0.0) -> 'np.ndarray'`

Demodulate single-sideband (USB or LSB). OUR code.

SSB transmits one sideband of an AM signal with the carrier suppressed. In a
complex baseband capture the two sidebands are ALREADY separated: positive
frequencies are the upper sideband, negative frequencies the lower. So we
select a sideband by keeping only positive (USB) or only negative (LSB)
frequency content, then take the real part as audio.

(Note: simply conjugating and taking the real part does NOT work --
real(z) == real(conj(z)) -- so sideband selection must happen in the
frequency domain, which is what we do here.)

bfo_hz applies a beat-frequency-oscillator shift to fine-tune pitch, as a
real radio's BFO does (user-controlled).

Returns the real demodulated audio.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `sideband` | `str` | `'usb'` |
| `bfo_hz` | `float` | `0.0` |


**Returns:** `np.ndarray`



---

## core.modulate — modulators

Inverse of demod: bits/symbols -> IQ.

Import: `import sdr_dsp.core.modulate`

### Functions

### `am_modulate(message: 'Any', modulation_index: 'float' = 0.5) -> 'np.ndarray'`

AM-modulate a real message into IQ. Inverse of am_demod. OUR code.

Amplitude modulation rides the message on the carrier envelope:
(1 + k*m) carrier. am_demod recovers it with an envelope detector. Keep
modulation_index <= 1 to avoid over-modulation (envelope going negative,
which the envelope detector can't undo).

message:          real message, roughly [-1, 1].
modulation_index: depth k of modulation (0..1). >1 over-modulates.

Returns complex64 IQ with the message in its magnitude.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `message` | `Any` | *required* |
| `modulation_index` | `float` | `0.5` |


**Returns:** `np.ndarray`



### `bpsk_modulate(bits: 'Any', samples_per_symbol: 'int' = 1, pulse_shaping: 'bool' = False, beta: 'float' = 0.35, span_symbols: 'int' = 8, pad_symbols: 'int' = 0) -> 'np.ndarray'`

BPSK: bit 1 -> +1, bit 0 -> -1 (phase 0 or pi). Inverse of bpsk_demod.

Carries one bit per symbol in the carrier phase. With pulse_shaping=False the
symbols are held rectangular (sps samples each); with pulse_shaping=True they
are RRC-shaped for a bandlimited spectrum (use a matched RRC filter on
receive). bpsk_demod recovers bits from the real part's sign: positive is
a 1, negative a 0 -- the mapping above is that convention, written out.

bits:               sequence of 0/1.
samples_per_symbol: samples per symbol (1 = one sample per symbol).
pulse_shaping:      RRC-shape the symbols if True.

Returns complex64 baseband.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | `1` |
| `pulse_shaping` | `bool` | `False` |
| `beta` | `float` | `0.35` |
| `span_symbols` | `int` | `8` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `cw_encode(text: 'str', samples_per_symbol: 'int') -> 'np.ndarray'`

Key a text message as Morse (CW): the on/off stream. Inverse of cw_decode.

Standard (PARIS) timing, in units of one dit: dit 1 on, dah 3 on, 1 off
inside a character, 3 off between characters, 7 off between words. The
result is a uint8 0/1 array with samples_per_symbol samples per unit,
starting with the first dit or dah and ending with the last; add silence
around it as needed. Speed: a dit of 1.2 / wpm seconds is wpm words per
minute, so samples_per_symbol = sample_rate * 1.2 / wpm.

To transmit: multiply a carrier by it (CW, for an SSB/CW receiver), or
multiply an audio tone by it and fm_modulate that (MCW, which an FM
receiver hears as a keyed tone).

text: letters, digits and the punctuation cw_decode knows (. , ? / ! + =),
      case-insensitive; any run of whitespace is one word gap. Anything
      else raises ValueError naming the character.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `text` | `str` | *required* |
| `samples_per_symbol` | `int` | *required* |


**Returns:** `np.ndarray`



### `dbpsk_modulate(bits: 'Any', samples_per_symbol: 'int' = 1, pulse_shaping: 'bool' = False, beta: 'float' = 0.35, span_symbols: 'int' = 8, pad_symbols: 'int' = 0) -> 'np.ndarray'`

Differential BPSK: bit 1 flips the phase by pi, bit 0 keeps it.
A reference symbol (phase 0) goes first, so N bits give N + 1 symbols;
dbpsk_demod returns the N bits from them. Needs no carrier phase on
receive.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | `1` |
| `pulse_shaping` | `bool` | `False` |
| `beta` | `float` | `0.35` |
| `span_symbols` | `int` | `8` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `dqpsk_modulate(bits: 'Any', samples_per_symbol: 'int' = 1, pulse_shaping: 'bool' = False, beta: 'float' = 0.35, span_symbols: 'int' = 8, pad_symbols: 'int' = 0) -> 'np.ndarray'`

Differential QPSK: each Gray-coded bit pair is a phase STEP of
0 / +90 / 180 / -90 degrees (00, 01, 11, 10), dqpsk_demod's convention.
A reference symbol goes first (N bits -> N/2 + 1 symbols).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | `1` |
| `pulse_shaping` | `bool` | `False` |
| `beta` | `float` | `0.35` |
| `span_symbols` | `int` | `8` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `fm_modulate(message: 'Any', sample_rate: 'float', deviation_hz: 'float') -> 'np.ndarray'`

FM-modulate a real message into IQ. Inverse of fm_demod. OUR code.

Frequency modulation encodes the message in the carrier's instantaneous
frequency: the IQ phase is the running integral of the message, scaled by
the deviation. fm_demod recovers it by differentiating the phase.

message:      real-valued message, expected roughly in [-1, 1].
sample_rate:  sample rate in Hz.
deviation_hz: peak frequency deviation (must match the demod's deviation_hz).

Returns unit-magnitude complex64 IQ (FM is constant-envelope).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `message` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `deviation_hz` | `float` | *required* |


**Returns:** `np.ndarray`



### `fsk_modulate(bits: 'Any', sample_rate: 'float', samples_per_symbol: 'int', deviation_hz: 'float', pad_symbols: 'int' = 0) -> 'np.ndarray'`

Binary FSK: bit selects one of two frequencies. Inverse of fsk_demod.

Bit 1 -> +deviation_hz, bit 0 -> -deviation_hz, encoded as a continuous-phase
frequency shift (CPFSK -- the phase is integrated so there are no jumps,
which keeps the spectrum clean). fsk_demod recovers bits from the
instantaneous frequency's sign.

bits:               sequence of 0/1.
sample_rate:        sample rate in Hz.
samples_per_symbol: samples per bit.
deviation_hz:       frequency shift magnitude (match the demod's threshold).
pad_symbols:        symbols of silence appended to EACH end of the burst
                    (default 0: exact legacy output). The first/last
                    symbols of an unpadded burst sit flush against the
                    buffer edges, where instantaneous-frequency and filter
                    edge effects corrupt them -- a loopback at zero delay
                    hides this; any real capture (arbitrary delay, burst
                    embedded in noise) exposes it. Use >= 4 for anything
                    leaving a same-buffer loopback.

Returns complex64 IQ, unit magnitude within the burst (FSK is
constant-envelope); the pad regions are silence.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `deviation_hz` | `float` | *required* |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `fsk_modulate_nlevel(symbols: 'Any', sample_rate: 'float', samples_per_symbol: 'int', deviations_hz: 'Any', pad_symbols: 'int' = 0) -> 'np.ndarray'`

M-FSK (continuous phase): symbol index k -> frequency deviations_hz[k].
Inverse of fsk_demod_nlevel with thresholds=deviations_hz. 4-FSK as in
DMR/P25 is deviations_hz=(-3d, -d, d, 3d).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `deviations_hz` | `Any` | *required* |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `gaussian_taps(sps: 'int', bt: 'float' = 0.5, span_symbols: 'int' = 4) -> 'np.ndarray'`

Gaussian pulse-shaping filter for GFSK/GMSK, unit DC gain.

bt: the 3 dB bandwidth times the symbol period (GSM 0.3, Bluetooth 0.5).
The taps sum to 1, so a long run of equal bits reaches the full
deviation. Odd length, centred.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `sps` | `int` | *required* |
| `bt` | `float` | `0.5` |
| `span_symbols` | `int` | `4` |


**Returns:** `np.ndarray`



### `gfsk_modulate(bits: 'Any', sample_rate: 'float', samples_per_symbol: 'int', deviation_hz: 'float', bt: 'float' = 0.5, span_symbols: 'int' = 4, pad_symbols: 'int' = 0) -> 'np.ndarray'`

Gaussian FSK: the +/-1 bit stream is smoothed by a Gaussian pulse
before frequency modulation, which narrows the spectrum (Bluetooth:
BT 0.5, h 0.32; many ISM sensors and pagers similar). Bit 1 -> +dev.
bt: bandwidth-time product of the Gaussian (smaller = narrower spectrum,
more ISI). fsk_demod demodulates it (use channel_bw_hz and
smooth_samples, as for FSK).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `deviation_hz` | `float` | *required* |
| `bt` | `float` | `0.5` |
| `span_symbols` | `int` | `4` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `msk_modulate(bits: 'Any', sample_rate: 'float', samples_per_symbol: 'int', pad_symbols: 'int' = 0) -> 'np.ndarray'`

Minimum-shift keying: continuous-phase FSK with modulation index 0.5
(deviation = symbol_rate / 4), the narrowest orthogonal FSK, and
constant envelope. Equivalent to fsk_modulate with deviation_hz =
sample_rate / (4 * samples_per_symbol); GMSK is gfsk_modulate with that
deviation and bt=0.3 (GSM).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `sample_rate` | `float` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `nask_modulate(symbols: 'Any', samples_per_symbol: 'int', levels: 'Any' = (0.0, 0.3333333333333333, 0.6666666666666666, 1.0), pad_symbols: 'int' = 0) -> 'np.ndarray'`

M-ASK: symbol index k (0..M-1) -> amplitude levels[k]. Inverse of
nask_slice (pass the same levels). The default is 4 evenly spaced
levels from off to full scale.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `levels` | `Any` | `(0.0, 0.3333333333333333, 0.6666666666666666, 1.0)` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `ook_modulate(bits: 'Any', samples_per_symbol: 'int', high: 'float' = 1.0, low: 'float' = 0.0, pad_symbols: 'int' = 0) -> 'np.ndarray'`

On-off keying: bit 1 -> carrier on, bit 0 -> off. Inverse of ook_slice.

The simplest digital modulation. Each bit becomes samples_per_symbol samples
at amplitude `high` (for 1) or `low` (for 0). ook_envelope + ook_slice
recover the bits by thresholding the magnitude.

bits:               sequence of 0/1.
samples_per_symbol: samples per bit.
pad_symbols:        symbols of silence appended to EACH end of the burst
                    (default 0: exact legacy output). The first/last
                    symbols of an unpadded burst sit flush against the
                    buffer edges, where instantaneous-frequency and filter
                    edge effects corrupt them -- a loopback at zero delay
                    hides this; any real capture (arbitrary delay, burst
                    embedded in noise) exposes it. Use >= 4 for anything
                    leaving a same-buffer loopback.

Returns complex64 baseband (real-valued amplitude, zero phase).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | *required* |
| `high` | `float` | `1.0` |
| `low` | `float` | `0.0` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `psk8_modulate(bits: 'Any', samples_per_symbol: 'int' = 1, pulse_shaping: 'bool' = False, beta: 'float' = 0.35, span_symbols: 'int' = 8, pad_symbols: 'int' = 0) -> 'np.ndarray'`

8-PSK: 3 Gray-coded bits per symbol, sector k at phase k*45 degrees.
Inverse of psk8_demod. len(bits) must be a multiple of 3.
Returns complex64, unit magnitude symbols.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | `1` |
| `pulse_shaping` | `bool` | `False` |
| `beta` | `float` | `0.35` |
| `span_symbols` | `int` | `8` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `pulse_shape(symbols: 'Any', sps: 'int', span_symbols: 'int' = 8, beta: 'float' = 0.35) -> 'np.ndarray'`

Upsample symbols and shape them with an RRC pulse. OUR code.

The standard transmit-side digital chain: take complex symbols (e.g. PSK
constellation points), upsample by sps, and convolve with a root-raised-cosine
pulse so the result is bandlimited and ISI-free when matched-filtered on
receive. Returns the shaped complex64 baseband signal.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `sps` | `int` | *required* |
| `span_symbols` | `int` | `8` |
| `beta` | `float` | `0.35` |


**Returns:** `np.ndarray`



### `qam16_modulate(bits: 'Any', samples_per_symbol: 'int' = 1, pulse_shaping: 'bool' = False, beta: 'float' = 0.35, span_symbols: 'int' = 8, pad_symbols: 'int' = 0) -> 'np.ndarray'`

16-QAM: 4 bits per symbol, 2 Gray-coded bits per axis (I first) on
levels {-3, -1, +1, +3}, scaled to unit average power (/sqrt(10)).
Inverse of qam16_demod. len(bits) must be a multiple of 4.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | `1` |
| `pulse_shaping` | `bool` | `False` |
| `beta` | `float` | `0.35` |
| `span_symbols` | `int` | `8` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `qpsk_modulate(bits: 'Any', samples_per_symbol: 'int' = 1, pulse_shaping: 'bool' = False, beta: 'float' = 0.35, span_symbols: 'int' = 8, gray: 'bool' = True, pad_symbols: 'int' = 0) -> 'np.ndarray'`

QPSK: 2 bits per symbol, Gray-coded quadrants. Inverse of qpsk_demod.

Pairs of bits map to the four points (1+1j, -1+1j, -1-1j, 1-1j)/sqrt(2) via
the same Gray convention qpsk_demod uses, so the round-trip is exact. The
bit count must be even (QPSK consumes bits in pairs); an odd count is a
ValueError rather than a silently dropped bit.

bits:               sequence of 0/1 (length must be even).
samples_per_symbol: samples per symbol.
pulse_shaping:      RRC-shape the symbols if True.
gray:               use Gray coding (match the demod).

Returns complex64 baseband.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `bits` | `Any` | *required* |
| `samples_per_symbol` | `int` | `1` |
| `pulse_shaping` | `bool` | `False` |
| `beta` | `float` | `0.35` |
| `span_symbols` | `int` | `8` |
| `gray` | `bool` | `True` |
| `pad_symbols` | `int` | `0` |


**Returns:** `np.ndarray`



### `rrc_taps(sps: 'int', span_symbols: 'int' = 8, beta: 'float' = 0.35) -> 'np.ndarray'`

Root-raised-cosine filter taps. OUR code.

sps:          samples per symbol (the upsampling factor).
span_symbols: how many symbols wide the pulse is (longer = sharper spectrum).
beta:         roll-off factor in [0, 1]; larger = more bandwidth, gentler.

Returns the normalized tap array. Used on BOTH ends: shape on transmit,
matched-filter with the same taps on receive (root * root = raised cosine,
the zero-ISI pulse).

The tap count is always odd, so there is a tap at t = 0 and shaped symbols
land on the sampling grid: sps * span_symbols + 1 taps, or one more when
sps * span_symbols is odd.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `sps` | `int` | *required* |
| `span_symbols` | `int` | `8` |
| `beta` | `float` | `0.35` |


**Returns:** `np.ndarray`



### `ssb_modulate(message: 'Any', sideband: 'str' = 'usb') -> 'np.ndarray'`

SSB-modulate a real message into IQ. Inverse of ssb_demod. OUR code.

Single-sideband keeps one sideband of the message's analytic signal and
suppresses the carrier and the other sideband. We build the analytic signal
(positive frequencies only) for USB; conjugate for LSB. ssb_demod recovers
the real message by selecting the matching sideband.

message:  real message.
sideband: "usb" (upper) or "lsb" (lower).

Returns complex64 IQ -- the single-sideband analytic signal.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `message` | `Any` | *required* |
| `sideband` | `str` | `'usb'` |


**Returns:** `np.ndarray`



### `upsample(symbols: 'Any', sps: 'int') -> 'np.ndarray'`

Insert sps-1 zeros between symbols (zero-stuffing). OUR code.

The first step of pulse shaping: place each symbol on the output grid, then
filter to spread it into a pulse. Returns a complex64 array sps times longer.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `symbols` | `Any` | *required* |
| `sps` | `int` | *required* |


**Returns:** `np.ndarray`



---

## core.features — fingerprint extractors

Device-impairment estimators and the EVM/fingerprint feature vector (also flattened into core; listed here as the unit they form).

Import: `import sdr_dsp.core.features`

### Functions

### `decide_symbols(rx_symbols: 'np.ndarray', constellation: 'np.ndarray') -> 'np.ndarray'`

Nearest-constellation-point decision for each received symbol.

A pure, fully vectorized minimum-distance slicer. Provided so callers who
have received symbols but not the ideal decisions can obtain ``s_hat``
without hiding the decision inside another function.

Parameters
----------
rx_symbols : np.ndarray
    Complex received symbols (one sample per symbol). Not mutated.
constellation : np.ndarray
    Complex array of the ideal constellation points.

Returns
-------
np.ndarray
    Complex array, same length as ``rx_symbols``, each entry one of the
    constellation points.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `rx_symbols` | `np.ndarray` | *required* |
| `constellation` | `np.ndarray` | *required* |


**Returns:** `np.ndarray`



### `error_vector(rx_symbols: 'np.ndarray', ref_symbols: 'np.ndarray') -> 'np.ndarray'`

Per-symbol error ``e_k = r_k - s_hat_k``.

Parameters
----------
rx_symbols : np.ndarray
    Complex received symbols. Not mutated.
ref_symbols : np.ndarray
    Ideal reference symbols of equal length (the decided or known-true
    constellation points).

Returns
-------
np.ndarray
    Complex error per symbol.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `rx_symbols` | `np.ndarray` | *required* |
| `ref_symbols` | `np.ndarray` | *required* |


**Returns:** `np.ndarray`



### `estimate_cfo_ppm(cfo_hz: 'float', carrier_hz: 'float') -> 'float'`

Convert an absolute CFO (Hz) into carrier-relative ppm.

ppm is the device-comparable unit: it normalizes out the carrier so that the
*same crystal* reads the same ppm regardless of which channel it's tuned to.
The absolute ``cfo_hz`` is expected to come from the library's existing
``measure.estimate_cfo`` (kept separate so this module stays a thin, testable
unit-conversion rather than duplicating the estimator).

Parameters
----------
cfo_hz : float
    Absolute carrier-frequency offset (Hz), e.g. from ``estimate_cfo``.
carrier_hz : float
    Nominal carrier frequency (Hz).

Returns
-------
float
    Offset in parts-per-million of the carrier.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `cfo_hz` | `float` | *required* |
| `carrier_hz` | `float` | *required* |


**Returns:** `float`



### `estimate_iq_imbalance(iq: 'np.ndarray') -> 'tuple[float, float]'`

Estimate I/Q gain/phase imbalance from second-order statistics.

For a proper (rotationally invariant) baseband signal the pseudo-covariance
``E[s^2]`` is zero. I/Q imbalance mixes in ``beta*conj(s)``, which makes
``E[r^2]`` nonzero; the ratio to the ordinary power ``E[|r|^2]`` recovers the
imbalance parameters.

.. warning::
    Valid only for **proper** modulations (``E[s^2] ~= 0``). Real hardware
    imbalance produces ``|c| << 1`` (an IRR of -25 dB corresponds to
    ``|c| ~= 0.1``); if ``|c| > 0.5`` the properness assumption has almost
    certainly failed (OOK, BPSK, a strong DC term, or a tone) and the
    returned numbers describe the modulation, not the device. A
    ``RuntimeWarning`` is emitted in that regime rather than silently
    returning garbage — measurement is still returned (the library never
    hides), but do not feed it to a classifier.

Parameters
----------
iq : np.ndarray
    Complex baseband. Should be roughly zero-mean; a DC term biases the
    pseudo-covariance, so remove DC first if present (the library's
    ``remove_dc`` does this). Not mutated.

Returns
-------
(gain_db, phase_deg) : tuple of float
    Estimated gain mismatch (dB) and phase mismatch (degrees). A balanced
    signal returns approximately (0.0, 0.0).

Notes
-----
Let ``c = E[r^2] / E[|r|^2]`` (normalized pseudo-covariance). Writing
``r = alpha*s + beta*conj(s)`` with proper ``s`` (``E[s^2]=0``)::

    E[|r|^2] = (|alpha|^2 + |beta|^2) * sigma^2
    E[r^2]   = 2 * alpha * beta * sigma^2
    => c     = 2*alpha*beta / (|alpha|^2 + |beta|^2)

The model also satisfies ``alpha = 1 - conj(beta)`` (from the definitions of
``alpha`` and ``beta``), which closes the system. A first-order guess
``beta ~ c/2`` is accurate only for gain-dominated imbalance; for
phase-dominated imbalance ``alpha`` is not real and the naive guess biases the
phase estimate. We therefore solve the fixed point::

    alpha = 1 - conj(beta)
    beta  = c * (|alpha|^2 + |beta|^2) / (2*alpha)

a few iterations of which converge for the small imbalances real hardware
exhibits. Then ``g*exp(-j*phi) = 2*alpha - 1`` recovers the parameters::

    gain_db = 20*log10(|2*alpha - 1|)
    phase   = -angle(2*alpha - 1)

Accuracy floor: this reads the signal's *own* residual ``E[s^2]`` as
imbalance. For finite random data ``E[s^2]`` is small but nonzero, setting a
sub-degree phase floor. Longer captures and pilot/known symbols reduce it;
for fingerprinting the floor is itself part of the (receiver-side) signature
to be controlled for.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `np.ndarray` | *required* |


**Returns:** `tuple[float, float]`



### `estimate_phase_noise_variance(iq: 'np.ndarray', reference: 'np.ndarray | None' = None) -> 'float'`

Estimate residual phase-error variance (a phase-noise proxy).

After the intended modulation and any bulk CFO are removed, what remains in
the phase is largely oscillator phase noise. Its variance is a compact,
device-linked summary. If a clean ``reference`` is supplied (e.g. the ideal
modulated signal in a closed-loop test), the phase error is measured against
it directly; otherwise the sample-to-sample phase increment variance is used,
which is insensitive to a constant residual CFO.

Parameters
----------
iq : np.ndarray
    Complex baseband (post-recovery). Not mutated.
reference : np.ndarray, optional
    Ideal signal of equal length. If given, variance of
    ``angle(iq * conj(reference))`` is returned.

Returns
-------
float
    Phase-error variance in rad^2. NaN when there is nothing to measure
    (no samples, or a single sample with no ``reference``).

Notes
-----
The differenced form removes a constant frequency offset (a linear phase
ramp differences to a constant, which the variance ignores), isolating the
random-walk component that phase noise contributes.

.. warning::
    The no-reference path measures the variance of ALL phase increments.
    On a still-modulated signal with phase/frequency content (FSK, PSK,
    GFSK) the modulation dominates that variance by orders of magnitude —
    an FSK deviation of a few kHz swamps a few-hundred-Hz linewidth. Use
    this either (a) against a ``reference`` in a closed-loop test, or
    (b) on the *residual* after demodulation/recovery has removed the
    intended modulation. On raw modulated captures it is a modulation
    feature, not a device feature.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `np.ndarray` | *required* |
| `reference` | `np.ndarray | None` | `None` |


**Returns:** `float`



### `evm_stats(errors: 'np.ndarray', ref_symbols: 'np.ndarray | None' = None, normalize: 'bool' = False) -> 'np.ndarray'`

Summarize the error cloud into a fixed feature vector.

Returns the moments described by :data:`EVM_FEATURE_NAMES`, in that order.
The higher moments (skew, kurtosis, I/Q correlation) are what separate a
receiver-noise-dominated cloud (Gaussian, symmetric, uncorrelated) from a
device-impairment-dominated one (structured, skewed, correlated).

.. note::
    For fingerprinting, weight the *shape* moments (skew, kurtosis,
    ``err_corr_iq``) over the *magnitude* features: ``evm_rms`` and
    ``evm_mean_mag`` scale directly with receiver noise, so at moderate SNR
    they are mostly a distance-to-antenna thermometer. A classifier fed the
    raw vector will happily learn the capture geometry from them unless
    SNR is controlled or the magnitude features are dropped/normalized.

Parameters
----------
errors : np.ndarray
    Complex per-symbol error from :func:`error_vector`. Not mutated.
ref_symbols : np.ndarray, optional
    Needed only if ``normalize=True``, to divide by the reference RMS.
normalize : bool, default False
    If True, scale the magnitude features by the reference RMS so EVM is
    expressed as a fraction (the conventional %EVM/100). Off by default to
    honor the no-hidden-normalization rule.

Returns
-------
np.ndarray
    Real-valued feature vector, length ``len(EVM_FEATURE_NAMES)``.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `errors` | `np.ndarray` | *required* |
| `ref_symbols` | `np.ndarray | None` | `None` |
| `normalize` | `bool` | `False` |


**Returns:** `np.ndarray`



### `fingerprint_vector(iq: 'np.ndarray', sample_rate: 'float', carrier_hz: 'float', cfo_hz: 'float' = 0.0, rx_symbols: 'np.ndarray | None' = None, ref_symbols: 'np.ndarray | None' = None) -> 'tuple[np.ndarray, tuple[str, ...]]'`

Assemble the full fingerprint feature vector for one capture.

The impairment features (imbalance, CFO ppm, phase-noise variance) are always
computed from the IQ. The EVM/error-cloud block is included only when both
``rx_symbols`` and ``ref_symbols`` are supplied (i.e. the caller has run a
demod far enough to have synchronized symbols and their decisions); otherwise
those slots are filled with NaN so the vector length stays fixed.

Parameters
----------
iq : np.ndarray
    Complex baseband for this capture (ideally post-recovery). Not mutated.
sample_rate : float
    Sample rate (Hz). Accepted for a stable call signature and NOT used
    by any current feature: every estimator here is sample-rate-free
    (ratios of powers, a phase variance, a ppm conversion from
    ``cfo_hz``/``carrier_hz``). It is kept so that a rate-dependent
    feature can be added without changing every caller.
carrier_hz : float
    Nominal carrier (Hz), for the ppm conversion.
cfo_hz : float, default 0.0
    Absolute CFO from ``measure.estimate_cfo``, passed in rather than
    recomputed here (keeps this module a thin assembler). 0 if unknown.
rx_symbols, ref_symbols : np.ndarray, optional
    Synchronized received symbols and their ideal references, for the EVM
    block. If either is None, EVM features are NaN.

Returns
-------
(vector, names) : tuple[np.ndarray, tuple[str, ...]]
    ``vector`` is float64 of length ``len(FEATURE_NAMES)``; ``names`` is
    :data:`FEATURE_NAMES`.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `np.ndarray` | *required* |
| `sample_rate` | `float` | *required* |
| `carrier_hz` | `float` | *required* |
| `cfo_hz` | `float` | `0.0` |
| `rx_symbols` | `np.ndarray | None` | `None` |
| `ref_symbols` | `np.ndarray | None` | `None` |


**Returns:** `tuple[np.ndarray, tuple[str, ...]]`



### `iq_image_ratio(iq: 'np.ndarray') -> 'float'`

Rotation-invariant I/Q-imbalance magnitude: ``|E[r^2]| / E[|r|^2]``.

Unlike the separate ``(gain_db, phase_deg)`` from
:func:`estimate_iq_imbalance`, this scalar is invariant to an unknown bulk
carrier phase rotation (a rotation by ``theta`` multiplies ``E[r^2]`` by
``exp(2j*theta)`` but leaves its magnitude unchanged). That makes it the
receiver-robust imbalance fingerprint: it depends on the transmitter's
image-rejection, not on where the receiver happened to sample the carrier
phase. Prefer this feature for classification; keep the split gain/phase for
diagnostics where the absolute axis orientation is known.

.. warning::
    This statistic assumes a **proper** modulation (``E[s^2] ~= 0``:
    QPSK, M-PSK for M>2, square QAM, GFSK). On an improper modulation it
    measures the *modulation*, not the device: a perfect, unimpaired OOK
    or BPSK signal reads ~1.0 (the maximum) because the signal's own
    pseudo-covariance is nonzero by construction. Gate on modulation
    class before trusting this as a fingerprint feature.

Parameters
----------
iq : np.ndarray
    Complex baseband (roughly zero-mean). Not mutated.

Returns
-------
float
    Non-negative image ratio. ~0 for a balanced signal; grows with imbalance.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `np.ndarray` | *required* |


**Returns:** `float`



---

## sources — receive seam

IQSource protocol and concrete sources.

Import: `import sdr_dsp.sources`

### Classes

### class `ArraySource`

The simplest source: wrap an in-memory complex64 array.

Useful for tests, synthetic signals, and feeding already-loaded data into
the same pipeline code a file or device would drive.


**Constructor:** `ArraySource(self, iq: 'np.ndarray', sample_rate: 'float', center_freq: 'float' = 0.0, block_size: 'int' = 65536) -> 'None'`

| Parameter | Type | Default |
|---|---|---|
| `iq` | `np.ndarray` | *required* |
| `sample_rate` | `float` | *required* |
| `center_freq` | `float` | `0.0` |
| `block_size` | `int` | `65536` |


**Methods:**

#### `blocks(self) -> 'Iterator[np.ndarray]'`

Yield the array in consecutive ``block_size`` slices (last may be short).


#### `read(self, n_samples: 'int') -> 'np.ndarray'`

Return the first n_samples of the array (all of it if it is shorter).

| Parameter | Type | Default |
|---|---|---|
| `n_samples` | `int` | *required* |




### class `FileSource`

An IQSource backed by a SigMF recording on disk.

sample_rate and center_freq come from the sidecar (read cheaply, without
loading the samples). blocks() streams the file in block_size chunks read
incrementally from disk; .iq loads the whole recording lazily if you ask.

Args:
    path:           the .iq / .sigmf-data / .sigmf-meta path.
    block_size:     samples per block from blocks().
    count:          limit reading to this many samples (None = whole file).
    offset_samples: skip this many samples from the start.


**Constructor:** `FileSource(self, path: 'str | os.PathLike[str]', block_size: 'int' = 65536, count: 'int | None' = None, offset_samples: 'int' = 0) -> 'None'`

| Parameter | Type | Default |
|---|---|---|
| `path` | `str | os.PathLike[str]` | *required* |
| `block_size` | `int` | `65536` |
| `count` | `int | None` | `None` |
| `offset_samples` | `int` | `0` |


**Methods:**

#### `blocks(self) -> 'Iterator[np.ndarray]'`

Yield the recording in block_size chunks, read from disk on demand.

Each block is read with its own seek+read, so memory use stays at one
block regardless of file size. If .iq has already been loaded (small-file
path), slice that instead of re-reading.


#### `read(self, n_samples: 'int') -> 'np.ndarray'`

Read up to n_samples from the start of THIS source's range (offset
and count respected, like blocks()). Streams from disk without loading
the whole file.

| Parameter | Type | Default |
|---|---|---|
| `n_samples` | `int` | *required* |




### class `IQSource`

Anything that can provide IQ samples plus the metadata to interpret them.

Attributes:
    sample_rate: samples per second (Hz).
    center_freq: RF center frequency the samples were captured at (Hz).

Implementations provide ``blocks()`` to stream decoded complex64 arrays.
A bounded source may also support ``read(n)``; unbounded/live sources need
only ``blocks()``.


**Constructor:** `IQSource(self, *args, **kwargs)`

| Parameter | Type | Default |
|---|---|---|
| `args` (*args) |  | *required* |
| `kwargs` (**kwargs) |  | *required* |


**Methods:**

#### `blocks(self) -> 'Iterator[np.ndarray]'`

Yield complex64 blocks until the source is exhausted or stopped.



**Attributes:**

- `sample_rate`: `float`
- `center_freq`: `float`



---

## sinks — output & transmit seam

TXSink protocol, file and plot sinks.

Import: `import sdr_dsp.sinks`

### Classes

### class `LoopbackSink`

A TXSink that 'transmits' into an in-memory buffer instead of a radio.

The transmit-side counterpart of ArraySource: it satisfies the TXSink
protocol but keeps every transmitted sample in `.buffer`, so the full stack
(ARQ -> modulate -> sink) can be wired and tested without hardware. Pair it
with an ArraySource on the receive side to close a software loop, optionally
through the simulated channel.

This is how the live-driver wiring is verified in software: the protocol
really drives a sink, the sink really receives the IQ -- only the antenna is
missing.


**Constructor:** `LoopbackSink(self, sample_rate: 'float', center_freq: 'float' = 0.0) -> 'None'`

| Parameter | Type | Default |
|---|---|---|
| `sample_rate` | `float` | *required* |
| `center_freq` | `float` | `0.0` |


**Methods:**

#### `clear(self) -> 'None'`

Reset the buffer and counter.


#### `transmit(self, iq: 'np.ndarray') -> 'None'`

Append a copy of the IQ to the in-memory buffer (no radio).

| Parameter | Type | Default |
|---|---|---|
| `iq` | `np.ndarray` | *required* |




### class `TXSink`

Anything that can transmit complex64 IQ at a center frequency.

Attributes:
    sample_rate: samples per second (Hz) the IQ is sampled at.
    center_freq: RF center frequency to transmit at (Hz).

Implementations provide ``transmit(iq)`` to send one buffer of complex64
samples. A device adapter handles gain, timing, and the half-duplex
TX/RX turnaround; the library only hands it baseband IQ.


**Constructor:** `TXSink(self, *args, **kwargs)`

| Parameter | Type | Default |
|---|---|---|
| `args` (*args) |  | *required* |
| `kwargs` (**kwargs) |  | *required* |


**Methods:**

#### `transmit(self, iq: 'np.ndarray') -> 'None'`

Transmit one buffer of complex64 IQ samples.

| Parameter | Type | Default |
|---|---|---|
| `iq` | `np.ndarray` | *required* |



**Attributes:**

- `sample_rate`: `float`
- `center_freq`: `float`



### Functions

### `plot_spectrogram(iq: 'np.ndarray', sample_rate: 'float', center_freq: 'float' = 0.0, nfft: 'int' = 1024, overlap: 'float' = 0.5, title: 'str | None' = None, show: 'bool' = True) -> 'tuple[Any, Any]'`

Plot a spectrogram waterfall. Returns (fig, ax).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `np.ndarray` | *required* |
| `sample_rate` | `float` | *required* |
| `center_freq` | `float` | `0.0` |
| `nfft` | `int` | `1024` |
| `overlap` | `float` | `0.5` |
| `title` | `str | None` | `None` |
| `show` | `bool` | `True` |


**Returns:** `tuple[Any, Any]`



### `plot_spectrum(iq: 'np.ndarray', sample_rate: 'float', center_freq: 'float' = 0.0, nfft: 'int' = 2048, title: 'str | None' = None, show: 'bool' = True) -> 'tuple[Any, Any]'`

Plot the PSD of a signal. Returns (fig, ax).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `iq` | `np.ndarray` | *required* |
| `sample_rate` | `float` | *required* |
| `center_freq` | `float` | `0.0` |
| `nfft` | `int` | `2048` |
| `title` | `str | None` | `None` |
| `show` | `bool` | `True` |


**Returns:** `tuple[Any, Any]`



### `write_iq(path: 'str | os.PathLike[str]', iq: 'np.ndarray', sample_rate: 'float', center_freq: 'float' = 0.0, **extra_global: 'Any') -> 'tuple[str, str]'`

Save complex64 IQ + a SigMF sidecar (cf32_le). Returns (data, meta) paths.

Pass-through to io.sigmf.save_iq; kept here so sinks are a uniform place to
look for "where results go". extra_global lands in the SigMF global object.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `path` | `str | os.PathLike[str]` | *required* |
| `iq` | `np.ndarray` | *required* |
| `sample_rate` | `float` | *required* |
| `center_freq` | `float` | `0.0` |
| `extra_global` (**kwargs) | `Any` | *required* |


**Returns:** `tuple[str, str]`



### `write_wav(path: 'str | os.PathLike[str]', audio: 'np.ndarray', sample_rate: 'float', normalize: 'bool' = True, headroom: 'float' = 0.9, percentile: 'float' = 99.9) -> 'str'`

Write a real audio array to a mono 16-bit WAV.

audio:      real-valued samples (e.g. demodulated output).
normalize:  scale to use the int16 range (with a little headroom). If
            False, audio is assumed already in [-1, 1].
headroom:   peak level when normalizing (0.9 = -1 dBFS-ish, avoids clipping).
percentile: the |audio| percentile treated as "full scale" when
            normalizing. 100 reproduces plain peak normalization.

Why a percentile instead of the peak: demodulated audio routinely carries
short transients far above the program material -- filter delay lines
settling, a phase discriminator fed a near-zero-magnitude sample, an IIR
starting from a zero accumulator. Dividing by the raw maximum lets one
such sample set the scale for the whole file, pushing everything else
toward zero: the file plays as a click followed by near-silence. Scaling
to a high percentile and clipping the few samples above it keeps the
program material at a sensible level. Trim known settling regions at the
source too; this is a backstop, not a substitute.

Returns the path written.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `path` | `str | os.PathLike[str]` | *required* |
| `audio` | `np.ndarray` | *required* |
| `sample_rate` | `float` | *required* |
| `normalize` | `bool` | `True` |
| `headroom` | `float` | `0.9` |
| `percentile` | `float` | `99.9` |


**Returns:** `str`



---

## io — file formats

SigMF load/save, annotations, metadata.

Import: `import sdr_dsp.io`

### Classes

### class `Annotation`

A labeled region of a recording, round-tripped to/from SigMF.

Maps to a SigMF annotation object. The two required fields locate the region
in time (sample_start + sample_count); the optional frequency edges locate it
in frequency, and label/comment/extra carry the human meaning.

Fields:
    sample_start:     first sample of the region.
    sample_count:     length of the region in samples.
    freq_lower_edge:  lower frequency bound (Hz), or None.
    freq_upper_edge:  upper frequency bound (Hz), or None.
    label:            short label (SigMF core:label), e.g. "key fob burst".
    comment:          longer note (SigMF core:comment).
    extra:            any additional namespaced keys to round-trip verbatim.


**Constructor:** `Annotation(self, sample_start: 'int', sample_count: 'int', freq_lower_edge: 'float | None' = None, freq_upper_edge: 'float | None' = None, label: 'str | None' = None, comment: 'str | None' = None, extra: 'dict' = <factory>) -> None`

| Parameter | Type | Default |
|---|---|---|
| `sample_start` | `int` | *required* |
| `sample_count` | `int` | *required* |
| `freq_lower_edge` | `float | None` | `None` |
| `freq_upper_edge` | `float | None` | `None` |
| `label` | `str | None` | `None` |
| `comment` | `str | None` | `None` |
| `extra` | `dict` | `<factory>` |


**Methods:**

#### `from_sigmf(d: 'dict') -> "'Annotation'"`

Parse a SigMF annotation dict back into an Annotation.

Recognized core: keys map to fields; anything else is preserved in
`extra` so a save -> load round-trip is lossless.

| Parameter | Type | Default |
|---|---|---|
| `d` | `dict` | *required* |


#### `time_span(self, sample_rate: 'float') -> 'tuple[float, float]'`

Convenience: (start_seconds, end_seconds) for this region.

| Parameter | Type | Default |
|---|---|---|
| `sample_rate` | `float` | *required* |


#### `to_sigmf(self) -> 'dict'`

Serialize to a SigMF annotation dict (core:-namespaced keys).



**Attributes:**

- `sample_start`: `int`
- `sample_count`: `int`
- `freq_lower_edge`: `float | None`
- `freq_upper_edge`: `float | None`
- `label`: `str | None`
- `comment`: `str | None`
- `extra`: `dict`



### Functions

### `bursts_to_annotations(spans: 'Sequence[tuple[int, int]]', label: 'str | None' = None, freq_lower_edge: 'float | None' = None, freq_upper_edge: 'float | None' = None) -> 'list[Annotation]'`

Convert find_bursts() output into Annotation objects. The detect->label
step in one call.

spans: a list of (start, stop) sample-index pairs (what find_bursts returns).
label: applied to every burst, optionally with an index suffix if it
       contains "{i}" (e.g. "burst {i}" -> "burst 0", "burst 1", ...).
freq_lower_edge / freq_upper_edge: optional frequency bounds applied to all.

Returns a list of Annotation ready to pass to save_iq(annotations=...).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `spans` | `Sequence[tuple[int, int]]` | *required* |
| `label` | `str | None` | `None` |
| `freq_lower_edge` | `float | None` | `None` |
| `freq_upper_edge` | `float | None` | `None` |


**Returns:** `list[Annotation]`



### `iq_info(path: 'str | os.PathLike[str]') -> 'dict[str, Any]'`

Inspect a recording WITHOUT loading the IQ data into memory.

Returns a dict with: meta, datatype, np_dtype, is_complex, itemsize,
bytes_per_sample, total_samples, sample_rate, center_freq. This is what lets
a streaming reader know how big the file is and how to seek into it without
reading the samples. Cheap: it stats the data file and parses the sidecar.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `path` | `str | os.PathLike[str]` | *required* |


**Returns:** `dict[str, Any]`



### `load_iq(path: 'str | os.PathLike[str]', count: 'int | None' = None, offset_samples: 'int' = 0) -> 'tuple[np.ndarray, dict[str, Any]]'`

Load a SigMF recording into complex64, using its sidecar to interpret.

path:           the .iq/.sigmf-data or .sigmf-meta path.
count:          max samples to read (None = all).
offset_samples: skip this many complex samples from the start.

Returns (iq_complex64, meta_dict). The datatype is read from the sidecar so
hackrfpy's ci8 captures decode correctly; everything is normalized to
complex64 in roughly [-1, 1). Raises ValueError if the sidecar does not
say what the datatype is.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `path` | `str | os.PathLike[str]` | *required* |
| `count` | `int | None` | `None` |
| `offset_samples` | `int` | `0` |


**Returns:** `tuple[np.ndarray, dict[str, Any]]`



### `read_annotations(path: 'str | os.PathLike[str]') -> 'list[Annotation]'`

Read the annotations from a recording's sidecar as Annotation objects.

Accepts any path form (.iq / .sigmf-data / .sigmf-meta). Returns a list of
Annotation, sorted by sample_start. Empty list if there are none.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `path` | `str | os.PathLike[str]` | *required* |


**Returns:** `list[Annotation]`



### `read_meta(path: 'str | os.PathLike[str]') -> 'dict[str, Any]'`

Read a .sigmf-meta sidecar into a dict. Accepts the meta or data path.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `path` | `str | os.PathLike[str]` | *required* |


**Returns:** `dict[str, Any]`



### `save_iq(path: 'str | os.PathLike[str]', iq: 'np.ndarray', sample_rate: 'float', center_freq: 'float' = 0.0, extra_global: 'dict[str, Any] | None' = None, annotations: 'Sequence[Annotation | dict[str, Any]] | None' = None) -> 'tuple[str, str]'`

Write complex64 IQ + a SigMF sidecar as cf32_le (processed-output type).

Writes <stem>.sigmf-data and <stem>.sigmf-meta. cf32_le is SigMF's canonical
complex-float type; we use it for processed output (vs hackrfpy's raw ci8).

annotations: an optional list of Annotation objects (or raw SigMF annotation
dicts) to record labeled regions of the capture. They round-trip: load_iq /
read_annotations read them back as Annotation objects.

extra_global adds keys to the sidecar's global object. It may not set
core:datatype, core:sample_rate or core:version, which describe the data
this function writes. Everything in it must be JSON-serializable (convert
numpy scalars with int()/float()); the sidecar is serialized before either
file is touched, so a bad value raises without disturbing an existing
recording at that path.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `path` | `str | os.PathLike[str]` | *required* |
| `iq` | `np.ndarray` | *required* |
| `sample_rate` | `float` | *required* |
| `center_freq` | `float` | `0.0` |
| `extra_global` | `dict[str, Any] | None` | `None` |
| `annotations` | `Sequence[Annotation | dict[str, Any]] | None` | `None` |


**Returns:** `tuple[str, str]`



---

## stream — orchestration

Pipeline and block-streaming.

Import: `import sdr_dsp.stream`

### Classes

### class `Pipeline`

A source + an ordered chain of block->block stages (and taps).

Build declaratively and run:

    pipe = (Pipeline(source)
            .add(StreamingFIR(taps), "filter")
            .add(StreamingFMDemod(fs, 75000), "demod")
            .tap(lambda b: meter.update(b)))      # live peek, flow unchanged
    audio = pipe.run()                            # or run(sink=write_audio)

Stages transform the block; taps observe it and return nothing (the original
block continues). Order matters and is preserved.

Use the ``Streaming*`` stages (``sdr_dsp.stream.stages``) for anything with
memory -- filters, mixers, the FM discriminator, resamplers. A bare core
function such as ``lambda b: fir_apply(b, taps)`` restarts its delay line
at every block and clicks at every seam; it is fine only for stages that
are genuinely per-sample (``to_db``, ``am_demod`` without dc_block, a
slicer) or for taps.


**Constructor:** `Pipeline(self, source: 'IQSource') -> 'None'`

| Parameter | Type | Default |
|---|---|---|
| `source` | `IQSource` | *required* |


**Methods:**

#### `add(self, fn: 'Callable[[np.ndarray], np.ndarray]', name: 'str | None' = None) -> 'Self'`

Append a transforming stage (block -> block).

| Parameter | Type | Default |
|---|---|---|
| `fn` | `Callable[[np.ndarray], np.ndarray]` | *required* |
| `name` | `str | None` | `None` |


#### `describe(self) -> 'str'`

Return the chain as inspectable text (the pipeline is data).


#### `flush(self) -> 'list[np.ndarray]'`

Drain the look-ahead held inside stages once the stream has ended.

Stages with internal look-ahead (``StreamingResampler``) hold back the
last few output samples until they know the stream is over; without a
flush that tail is silently lost. This walks the chain in order: each
stage that exposes ``flush()`` is asked for its tail, and that tail is
threaded through every LATER stage (taps included) exactly like a
normal block -- so a downstream stage with its own look-ahead receives
the upstream tail before being flushed itself.

Returns the list of non-empty processed tail blocks (usually 0 or 1).
``run()`` and ``stream()`` call this when the source is exhausted;
call it yourself only if you drive ``process_block`` by hand.
Flushing twice is harmless: a drained stage returns nothing.


#### `process_block(self, block: 'np.ndarray') -> 'np.ndarray'`

Thread a single block through every stage. Useful for testing and
for driving the pipeline from an external loop (e.g. a GUI timer).

| Parameter | Type | Default |
|---|---|---|
| `block` | `np.ndarray` | *required* |


#### `run(self, sink: 'Callable[[np.ndarray], Any] | None' = None, profile: 'bool' = False, max_blocks: 'int | None' = None) -> 'list[np.ndarray] | None | tuple[list[np.ndarray] | None, PipelineStats]'`

Pull blocks from the source, process each, deliver to sink.

sink:       callable(result_block) -> None. If None, results are
            collected and returned as a list.
profile:    if True, also return PipelineStats (per-stage timing).
max_blocks: stop after this many blocks (useful for live sources).

When the source runs dry the stages are flushed (see ``flush``) and
any tail is delivered like a final block, so a Pipeline run produces
the same sample count as the whole-record function. Stopping early via
``max_blocks`` does NOT flush: the stream was cut, not ended.

Exactly ``max_blocks`` blocks are pulled from the source -- the limit
is checked before asking for the next block, so nothing is taken from
a live source and thrown away, and a second ``run`` carries on with
the very next block. It follows that a finite source holding exactly
``max_blocks`` blocks counts as cut (the run cannot know it was the
end without pulling one more) and is not flushed; call ``flush()``
yourself if you know the stream is over.

Returns the result list (or None if a sink was given); if profile,
returns (results_or_None, PipelineStats).

| Parameter | Type | Default |
|---|---|---|
| `sink` | `Callable[[np.ndarray], Any] | None` | `None` |
| `profile` | `bool` | `False` |
| `max_blocks` | `int | None` | `None` |


#### `stream(self, max_blocks: 'int | None' = None) -> 'Iterator[np.ndarray]'`

Run as a generator, yielding each processed block lazily.

This is the bridge to the generator-chain style: a Pipeline can be
consumed lazily, so it composes with other generators and stays
memory-friendly for long/continuous streams. Like ``run``, it flushes
the stages' look-ahead when the source is exhausted (not when cut by
``max_blocks``) and yields any tail as a final block.

| Parameter | Type | Default |
|---|---|---|
| `max_blocks` | `int | None` | `None` |


#### `tap(self, fn: 'Callable[[np.ndarray], Any]', name: 'str | None' = None) -> 'Self'`

Append an observing stage (block -> ignored). Flow is unchanged.

A tap is how live display attaches: fn receives the current block and
does whatever it likes (update a plot, accumulate a message) without
affecting what the next stage sees.

| Parameter | Type | Default |
|---|---|---|
| `fn` | `Callable[[np.ndarray], Any]` | *required* |
| `name` | `str | None` | `None` |




### class `PipelineStats`

Per-stage timing/throughput, collected when run(profile=True).


**Constructor:** `PipelineStats(self, blocks: 'int' = 0, samples_in: 'int' = 0, per_stage_seconds: 'dict' = <factory>) -> None`

| Parameter | Type | Default |
|---|---|---|
| `blocks` | `int` | `0` |
| `samples_in` | `int` | `0` |
| `per_stage_seconds` | `dict` | `<factory>` |


**Attributes:**

- `blocks`: `int`
- `samples_in`: `int`
- `per_stage_seconds`: `dict`



### class `Stage`

One step in a pipeline: a named block->block operation, or a tap.


**Constructor:** `Stage(self, name: 'str', fn: 'Callable', is_tap: 'bool' = False) -> None`

| Parameter | Type | Default |
|---|---|---|
| `name` | `str` | *required* |
| `fn` | `Callable` | *required* |
| `is_tap` | `bool` | `False` |


**Attributes:**

- `name`: `str`
- `fn`: `Callable`
- `is_tap`: `bool`



### class `StreamingDecimator`

Keep every ``factor``-th sample, with the sampling phase carried.

Plain ``block[::factor]`` restarts the phase at each block, so unless every
block length is a multiple of ``factor`` the output has a different
(and drifting) sample grid from ``whole[::factor]``. This remembers how
many samples into the stride the last block ended. No filtering -- put a
``StreamingFIR`` (or use ``StreamingResampler``) in front of it.


**Constructor:** `StreamingDecimator(self, factor: 'int') -> 'None'`

| Parameter | Type | Default |
|---|---|---|
| `factor` | `int` | *required* |


**Methods:**

#### `reset(self) -> 'None'`

Forget all carried history, e.g. after a retune or a stream restart.




### class `StreamingDeemphasis`

``deemphasis`` carried across blocks, exactly.

The de-emphasis filter is a first-order IIR (see deemphasis_coefficients);
its state is carried with scipy's ``lfilter`` ``zi``/``zf`` mechanism, so
the streamed output is identical to the whole-record one rather than
close to it, with no warm-up region to discard.


**Constructor:** `StreamingDeemphasis(self, sample_rate: 'float', tau_us: 'float' = 75.0) -> 'None'`

| Parameter | Type | Default |
|---|---|---|
| `sample_rate` | `float` | *required* |
| `tau_us` | `float` | `75.0` |


**Methods:**

#### `reset(self) -> 'None'`

Forget all carried history, e.g. after a retune or a stream restart.




### class `StreamingFIR`

``fir_apply`` with its delay line carried across blocks (overlap-save).

Output for a stream of blocks is identical to ``fir_apply`` on the
concatenated stream: the previous block's last ``len(taps) - 1`` samples
are prepended, filtered, and discarded, which is exactly the history a
causal FIR has at that point.

Delay: causal, like ``fir_apply`` -- (len(taps) - 1) / 2 samples for a
linear-phase filter. It is not compensated (a block-by-block filter
cannot see the future); account for it downstream if alignment matters.


**Constructor:** `StreamingFIR(self, taps: 'np.ndarray') -> 'None'`

| Parameter | Type | Default |
|---|---|---|
| `taps` | `np.ndarray` | *required* |


**Methods:**

#### `reset(self) -> 'None'`

Forget all carried history, e.g. after a retune or a stream restart.




### class `StreamingFMDemod`

``fm_demod`` with the previous sample carried.

The discriminator differences consecutive phases, so the first output of a
block needs the last input of the block before it. The very first block
has no predecessor and yields ``len(block) - 1`` samples; every later block
yields ``len(block)``, so the concatenated stream equals ``fm_demod`` on the
whole record (which is one shorter than its input).

``deviation_hz`` and ``sample_rate`` follow ``fm_demod``: both given scales
to roughly normalized audio, otherwise raw radians/sample.


**Constructor:** `StreamingFMDemod(self, sample_rate: 'float | None' = None, deviation_hz: 'float | None' = None) -> 'None'`

| Parameter | Type | Default |
|---|---|---|
| `sample_rate` | `float | None` | `None` |
| `deviation_hz` | `float | None` | `None` |


**Methods:**

#### `reset(self) -> 'None'`

Forget all carried history, e.g. after a retune or a stream restart.




### class `StreamingIIR`

``iir_apply`` with the second-order sections' state carried across
blocks. Output for a stream of blocks is identical to ``iir_apply`` on
the concatenated stream (both start from rest).


**Constructor:** `StreamingIIR(self, sos: 'np.ndarray') -> 'None'`

| Parameter | Type | Default |
|---|---|---|
| `sos` | `np.ndarray` | *required* |


**Methods:**

#### `reset(self) -> 'None'`

Forget the filter state, e.g. after a retune.




### class `StreamingMixer`

``frequency_shift`` with a phase-continuous local oscillator.

``frequency_shift`` builds its LO from ``t = arange(n) / fs``, so every
block starts the oscillator at phase 0 -- a phase step at every seam that
smears energy across the band. This tracks the absolute sample index and
continues the LO from where the previous block left it. Output matches
``frequency_shift`` on the whole record.


**Constructor:** `StreamingMixer(self, sample_rate: 'float', shift_hz: 'float') -> 'None'`

| Parameter | Type | Default |
|---|---|---|
| `sample_rate` | `float` | *required* |
| `shift_hz` | `float` | *required* |


**Methods:**

#### `reset(self) -> 'None'`

Forget all carried history, e.g. after a retune or a stream restart.




### class `StreamingPSD`

``psd`` over a live stream: one averaged spectrum per ``avg`` frames.

Feed blocks of any size; the stage buffers them and computes ``psd()`` of
every complete run of ``avg * nfft`` samples (the math is ``core.psd``
itself, not a copy, so the numbers are the ones ``psd()`` gives on the
same samples -- to the bit). A call returns the NEWEST spectrum completed
by that block, or None if none completed; every spectrum the call
completed is in ``.last_batch`` (usually zero or one entry; several when a
block is larger than ``avg * nfft``). A display wants the return value; an
analysis that must see every spectrum reads ``last_batch``. The buffer
never holds more than ``avg * nfft - 1`` samples between calls. (A first
version computed at most one spectrum per call, so a stream delivering
64k-sample blocks to a 1024-point stage buffered ~63k samples per call
without bound.)

nfft, window, scaling: as for ``psd``; scaling defaults to "dbfs" because
  a display is the usual consumer (see ``psd`` for the two scales).
avg: frames per emitted spectrum (Welch averaging depth). 1 = every frame.
sample_rate, center_freq: for the frequency axis. With sample_rate None the
  axis is in cycles/sample and only "dbfs" scaling is allowed ("density"
  needs the rate).

``frames_emitted`` counts every spectrum ever computed.
``retune(center_freq)`` relabels ``.freqs`` and keeps the buffered
samples, for a DISPLAY retune where the samples this stage sees have not
changed (the mixer sits downstream of the spectrum tap, say) or where a
one-frame blend across the seam is acceptable; pass ``drop_buffer=True``
(or call ``reset()``) when the RF centre actually moved, so a spectrum
never straddles two centre frequencies.


**Constructor:** `StreamingPSD(self, nfft: 'int' = 1024, avg: 'int' = 1, window: 'str | np.ndarray | None' = 'hann', scaling: 'str' = 'dbfs', sample_rate: 'float | None' = None, center_freq: 'float' = 0.0) -> 'None'`

| Parameter | Type | Default |
|---|---|---|
| `nfft` | `int` | `1024` |
| `avg` | `int` | `1` |
| `window` | `str | np.ndarray | None` | `'hann'` |
| `scaling` | `str` | `'dbfs'` |
| `sample_rate` | `float | None` | `None` |
| `center_freq` | `float` | `0.0` |


**Methods:**

#### `reset(self) -> 'None'`

Drop buffered samples (e.g. after an RF retune). Keeps the axis/config.


#### `retune(self, center_freq: 'float', drop_buffer: 'bool' = False) -> 'None'`

Move the frequency axis to a new centre; optionally drop the buffer.

The axis is a pure relabel (same bins, same spacing), so the buffered
samples carry over and the next spectrum is still a full ``avg``-frame
average. Set drop_buffer=True when the samples arriving from now on
are from a different RF centre than the ones already buffered.

| Parameter | Type | Default |
|---|---|---|
| `center_freq` | `float` | *required* |
| `drop_buffer` | `bool` | `False` |




### class `StreamingResampler`

``resample_poly`` made block-continuous.

``resample_poly`` is zero-phase: it compensates the anti-alias filter's
group delay, so an output sample depends on input both behind and AHEAD
of it. A streaming version therefore needs history on both sides. Past
context is carried from the previous block; future context is obtained by
holding the newest samples back until the next block arrives, instead of
letting the filter see zeros there. The price is ``latency_samples`` of
input delay (a fraction of a millisecond at audio rates); the payoff is
output identical to resampling the whole stream at once, apart from the
held-back tail, which ``flush()`` emits when the stream ends.

``up``/``down`` are the output/input rates (any common factor is removed).


**Constructor:** `StreamingResampler(self, up: 'int', down: 'int', half_len: 'int' = 10, window: 'str' = 'hamming') -> 'None'`

| Parameter | Type | Default |
|---|---|---|
| `up` | `int` | *required* |
| `down` | `int` | *required* |
| `half_len` | `int` | `10` |
| `window` | `str` | `'hamming'` |


**Methods:**

#### `flush(self) -> 'np.ndarray'`

Emit the output for samples still held back for look-ahead.

Pads the future with zeros, exactly as ``resample_poly`` does at the
end of a whole record; call once when the stream ends.


#### `reset(self) -> 'None'`

Forget all carried history, e.g. after a retune or a stream restart.




---

## link — ARQ protocol

Reliable acknowledged messaging.

Import: `import sdr_dsp.link`

### Classes

### class `ARQ`

Event-driven ARQ engine. window_size=1 is stop-and-wait; N is windowed.

Args:
    window_size:  max frames in flight (1 = stop-and-wait).
    timeout_ticks: ticks to wait for an ACK before retransmitting.
    max_retries:  retransmit attempts before giving up on a frame.
    seq_mod:      sequence-number modulus (must be >= 2*window_size so the
                  window never aliases; defaults to 2*window_size).
    cumulative_ack: if True, the receiver acknowledges the highest
                  contiguously-received seq (one ACK confirms everything up
                  to it) instead of each frame individually. Correct under
                  loss; the traffic saving only appears with batched arrival.
                  Default False (Selective Repeat, per-frame ACK).


**Constructor:** `ARQ(self, window_size: 'int' = 1, timeout_ticks: 'int' = 10, max_retries: 'int' = 5, seq_mod: 'int | None' = None, cumulative_ack: 'bool' = False) -> 'None'`

| Parameter | Type | Default |
|---|---|---|
| `window_size` | `int` | `1` |
| `timeout_ticks` | `int` | `10` |
| `max_retries` | `int` | `5` |
| `seq_mod` | `int | None` | `None` |
| `cumulative_ack` | `bool` | `False` |


**Methods:**

#### `on_event(self, event: 'tuple[Any, ...]') -> 'None'`

Feed one event to the machine. Updates state, may queue intentions.

| Parameter | Type | Default |
|---|---|---|
| `event` | `tuple[Any, ...]` | *required* |


#### `poll(self) -> 'list[tuple[Any, ...]]'`

Return and clear the pending intentions emitted so far.


#### `reset(self) -> 'None'`

Return to the initial state: nothing queued, in flight, buffered or
expected; sequence numbers restart at 0; the failure latch clears.
Both ends of a link must reset together, or their sequence numbers
disagree.


#### `send(self, data: 'bytes') -> 'None'`

Queue a message for reliable delivery (an application event).

Raises RuntimeError once the link has failed (a frame exhausted its
retries); call reset() on both ends to start a fresh session. Raises
ValueError for a message longer than MAX_MESSAGE_BYTES (253): it
cannot fit in one frame, and queueing it would leave it "in flight"
forever -- never transmitted, retried until the link failed.

| Parameter | Type | Default |
|---|---|---|
| `data` | `bytes` | *required* |




### class `EventLog`

A structured, replayable record of a protocol exchange.

Each record is a flat dict with named fields (tick, station, dir, type, seq,
crc_ok, payload_hex, note) -- deliberately tool-friendly, so the JSON can be
transformed into pcap/Wireshark, dropped into pandas, etc., rather than being
an insular format. Replay only needs the inbound events; the full log
(including emitted intentions) is kept for inspection.

Two fields exist for replay rather than for reading: ``raw_hex`` is the
exact payload bytes (type/seq/payload_hex are a decoded view, and cannot
represent a frame type the protocol does not know), and ``fed`` on an rx
record says whether the engine was actually given that frame.


**Constructor:** `EventLog(self, records: 'list' = <factory>) -> None`

| Parameter | Type | Default |
|---|---|---|
| `records` | `list` | `<factory>` |


**Methods:**

#### `load(path: 'str | os.PathLike[str]') -> 'EventLog'`

Load a log saved by save().

| Parameter | Type | Default |
|---|---|---|
| `path` | `str | os.PathLike[str]` | *required* |


#### `record(self, tick: 'int', station: 'str', direction: 'str', payload: 'bytes | None' = None, crc_ok: 'bool | None' = None, note: 'str' = '', fed: 'bool | None' = None) -> 'None'`

Append one structured event record. payload is the protocol payload
bytes (decoded into type/seq for readability, and kept verbatim as
raw_hex). fed: for an rx record, whether the engine was given it.

| Parameter | Type | Default |
|---|---|---|
| `tick` | `int` | *required* |
| `station` | `str` | *required* |
| `direction` | `str` | *required* |
| `payload` | `bytes | None` | `None` |
| `crc_ok` | `bool | None` | `None` |
| `note` | `str` | `''` |
| `fed` | `bool | None` | `None` |


#### `save(self, path: 'str | os.PathLike[str]') -> 'str'`

Write the log as indented JSON.

| Parameter | Type | Default |
|---|---|---|
| `path` | `str | os.PathLike[str]` | *required* |



**Attributes:**

- `records`: `list`



### class `LiveLink`

Drive one ARQ engine over real radio: a TXSink to transmit, an IQSource
to receive.

This is the structural bridge from the pure protocol to hardware. It turns
the engine's ("tx", payload) intentions into modulate -> sink.transmit(), and
turns received IQ into ("rx", payload, crc_ok) events fed back to the engine.
It does NOT implement a radio -- it drives whatever TXSink/IQSource you give
it, so a LoopbackSink tests the wiring and a real device adapter on the
bench does the real thing.

HONESTY: half-duplex turnaround timing, real device latency, and whether the
tick-based timeouts map onto hardware are exactly the things that can only be
settled on a bench. This class makes the wiring correct and testable; it does
not and cannot prove over-the-air behavior in software.

Args:
    engine:     an ARQ instance.
    sink:       a TXSink (transmit side).
    modulate:   payload_bytes -> iq  (build_frame + a modulator).
    demodulate: iq -> [frames]       (a demod + find_frames), used on RX.
    log:        optional EventLog to record the exchange (for later replay).
    station:    label for the log ("A"/"B").
    carry_samples: how many trailing IQ samples to carry from each
        on_rx_iq() call into the next. A streaming receiver delivers
        blocks at arbitrary boundaries, and a frame split across two
        blocks is invisible to both halves' demod -- silently lost. Set
        this to at least one full frame's length in samples (frame bits x
        samples_per_symbol, plus padding) and the overlap guarantees every
        frame lands whole in some window. Default 0 preserves the old
        per-block behavior, which is only correct when the caller
        delivers burst-aligned segments (e.g. via find_bursts, or the
        whole-buffer LoopbackSink loop). A frame that falls entirely
        inside the overlap would be found again on the next call; those
        repeats are recognized (the carried tail is demodulated on its
        own to see which frames it already holds) and dropped once each,
        so the engine sees every received frame exactly once. That
        matters: sequence numbers wrap, so a stale ACK found a second
        time could acknowledge a NEW frame reusing its number. A genuine
        retransmission with identical bytes arrives in new samples and is
        still delivered. The cost is one extra demodulate() of the tail
        per call.


**Constructor:** `LiveLink(self, engine: 'ARQ', sink: 'TXSink', modulate: 'Callable[[bytes], np.ndarray]', demodulate: 'Callable[[np.ndarray], list[dict[str, Any]]]', log: 'EventLog | None' = None, station: 'str' = 'A', carry_samples: 'int' = 0) -> 'None'`

| Parameter | Type | Default |
|---|---|---|
| `engine` | `ARQ` | *required* |
| `sink` | `TXSink` | *required* |
| `modulate` | `Callable[[bytes], np.ndarray]` | *required* |
| `demodulate` | `Callable[[np.ndarray], list[dict[str, Any]]]` | *required* |
| `log` | `EventLog | None` | `None` |
| `station` | `str` | `'A'` |
| `carry_samples` | `int` | `0` |


**Methods:**

#### `on_rx_iq(self, iq: 'np.ndarray') -> 'list[Intent]'`

Feed received IQ: demodulate, find frames, deliver each as an rx
event. Returns the app outputs produced.

With carry_samples > 0, the tail of the previous call's IQ is
prepended so frames straddling a block boundary are still found.

| Parameter | Type | Default |
|---|---|---|
| `iq` | `np.ndarray` | *required* |


#### `pump(self) -> 'list[Intent]'`

Flush the engine's pending intentions: transmit any tx, return the
app-level outputs (deliver/done/failed). Call after feeding events.


#### `send(self, data: 'bytes') -> 'list[Intent]'`

Queue an application message and flush.

| Parameter | Type | Default |
|---|---|---|
| `data` | `bytes` | *required* |


#### `tick(self) -> 'list[Intent]'`

Advance one logical tick (drives timeouts/retransmits).




### Functions

### `make_channel_transport(modulate: 'Callable[[bytes], np.ndarray]', demodulate: 'Callable[[np.ndarray], list[dict[str, Any]]]', channel: 'Callable[[np.ndarray], np.ndarray]', drop_predicate: 'Callable[[], bool] | None' = None) -> 'Transport'`

Build a transport that runs a payload through modulate -> channel ->
demodulate -> framing, returning (crc_ok, recovered_payload | None).

modulate:   payload_bytes -> iq      (build_frame + a modulator)
demodulate: iq -> [frames]           (a demod + find_frames)
channel:    iq -> iq                 (apply_channel, partial-applied)
drop_predicate: optional callable() -> bool to force a drop (for demos).

This is the bridge from the abstract protocol to the real DSP chain. It's how
the sim driver exercises the protocol over the simulated channel.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `modulate` | `Callable[[bytes], np.ndarray]` | *required* |
| `demodulate` | `Callable[[np.ndarray], list[dict[str, Any]]]` | *required* |
| `channel` | `Callable[[np.ndarray], np.ndarray]` | *required* |
| `drop_predicate` | `Callable[[], bool] | None` | `None` |


**Returns:** `Transport`



### `pack_payload(frame_type: 'int', seq: 'int', data: 'bytes' = b'') -> 'bytes'`

Build a protocol payload: [type][seq][data]. Returns bytes.

This goes inside build_frame() as the payload. seq is taken mod 256.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `frame_type` | `int` | *required* |
| `seq` | `int` | *required* |
| `data` | `bytes` | `b''` |


**Returns:** `bytes`



### `perfect_transport(payload: 'bytes') -> 'tuple[bool, bytes | None]'`

A lossless transport: every frame arrives, CRC ok.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `payload` | `bytes` | *required* |


**Returns:** `tuple[bool, bytes | None]`



### `replay(log: 'EventLog', engine: 'ARQ', station: 'str') -> 'list[Intent]'`

Feed a recorded log's inbound events for `station` to a fresh engine and
return the intentions it produces -- reproducing the original run with no
transmission.

Only the rx events (and ticks) drive the engine; tx records in the log were
the *output* of the original run and are recomputed here. This is the
zero-TX demo path: load a saved exchange and watch the protocol re-derive it.

The engine is given exactly what the live engine was given: the recorded
payload bytes, and only the frames the live driver actually fed it (a
frame with a bad CRC or too short for a header is logged but not fed).
Logs written before raw_hex/fed were recorded replay from the decoded
fields, as they always did.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `log` | `EventLog` | *required* |
| `engine` | `ARQ` | *required* |
| `station` | `str` | *required* |


**Returns:** `list[Intent]`



### `run_link(messages: 'Sequence[bytes]', window_size: 'int' = 1, transport: 'Transport | None' = None, timeout_ticks: 'int' = 10, max_retries: 'int' = 5, max_ticks: 'int' = 500) -> 'tuple[list[bytes], EventLog]'`

Send a list of messages from station A to station B over a sim link.

The concrete, readable entry point: hides the event plumbing for the common
"run it in simulation" case. Returns (received_by_b, log).

    received, log = run_link([b"hello", b"world"])
    log.save("exchange.json")          # then replay later with zero TX

transport defaults to a perfect link; pass a channel transport (see
make_channel_transport) to run over the simulated-channel DSP chain.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `messages` | `Sequence[bytes]` | *required* |
| `window_size` | `int` | `1` |
| `transport` | `Transport | None` | `None` |
| `timeout_ticks` | `int` | `10` |
| `max_retries` | `int` | `5` |
| `max_ticks` | `int` | `500` |


**Returns:** `tuple[list[bytes], EventLog]`



### `run_sim(station_a: 'ARQ', station_b: 'ARQ', max_ticks: 'int' = 200, transport: 'Transport | None' = None, log: 'EventLog | None' = None) -> 'tuple[list[bytes], list[bytes], EventLog]'`

Drive two ARQ engines until both are idle or max_ticks is reached.

station_a, station_b: ARQ engines (already given their send() messages).
transport: a transport callable (default: perfect_transport).
log: an EventLog to record into (created if None).

Returns (delivered_to_a, delivered_to_b, log) where delivered_* are the
payloads each station's app received (in order).


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `station_a` | `ARQ` | *required* |
| `station_b` | `ARQ` | *required* |
| `max_ticks` | `int` | `200` |
| `transport` | `Transport | None` | `None` |
| `log` | `EventLog | None` | `None` |


**Returns:** `tuple[list[bytes], list[bytes], EventLog]`



### `type_name(t: 'int') -> 'str'`

Human name for a frame type byte.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `t` | `int` | *required* |


**Returns:** `str`



### `unpack_payload(payload: 'bytes') -> 'tuple[int, int, bytes]'`

Parse a protocol payload. Returns (frame_type, seq, data).

Raises ValueError if too short to hold the 2-byte header.


**Parameters:**

| Parameter | Type | Default |
|---|---|---|
| `payload` | `bytes` | *required* |


**Returns:** `tuple[int, int, bytes]`



---

