"""Gain search: find receiver gain settings that capture a usable signal.

OUR code. Device-agnostic in two layers:

* ``search_gain_model`` is the general engine. It drives an arbitrary radio
  described by a :class:`GainModel` -- a set of named gain STAGES, each either
  a "frontend" stage (improves signal-to-noise: RF amp, LNA, a tuner's single
  gain) or a "level" stage (adjusts ADC level after SNR is set: the HackRF's
  VGA). The caller supplies ``probe(settings) -> iq``; the engine decides where
  to point the gain. This is what keeps the search from being HackRF-locked --
  point it at ``rtlsdr_gain_model(...)`` (one knob, no separate level stage) and
  the same algorithm works.
* ``search_gain`` is the HackRF specialization kept for existing callers: the
  familiar ``probe(lna, vga, amp)`` signature and ``{lna, vga, amp, ...}``
  result. It builds the HackRF model and delegates to the engine.

Why level alone is not enough
-----------------------------
The old searches walked the VGA until the peak ADC level landed in a target
window. That converges -- but on the wrong thing. The VGA sits after the point
in the chain where the signal-to-noise ratio is already decided, so raising it
amplifies signal and receiver noise together: on a weak antenna the search
happily lifts the NOISE FLOOR into the target window, reports success, and the
recording is hiss at a healthy-looking level. Only the front end -- the RF amp
and the LNA -- improves what is there to record.

So the search runs in two stages when a quality metric is available:

1. **Front end for SNR.** Probe each frontend combination and score it with
   the caller's ``quality`` function, with the level stage set so the ADC is
   actually driven (``SCORE_MIN_COUNTS`` or more): a starved 8-bit ADC adds
   its own quantization noise and scores every front end as noise. Keep the
   front end that measures best; on ties prefer less gain.

   The "VGA does not change SNR" premise holds only above that level. Bench
   data (HackRF One, 2026-12-23): on 97.9 MHz at LNA 32 the pilot read +9 dB
   at VGA 6 (3 counts), +35 dB at VGA 24 (10 counts) and +37 dB at VGA 42
   (65 counts). Scoring every front end at VGA 0, as this used to, put the
   ADC at 2-3 counts: a station giving +20 dB once driven scored +1.6 dB and
   was reported "too_weak", and a weaker one was given LNA 0 because, all
   scores being noise, the tie went to the least gain.
2. **Level.** With the front end fixed, walk the level stage until the peak ADC
   level sits in the target window. On a radio with no separate level stage
   (e.g. an RTL-SDR's single gain), this walks the SNR-chosen frontend knob
   itself, trading a little SNR for a sane level rather than pretending a
   second knob exists.

Without a quality metric it falls back to the level-only walk, escalating
through the remaining frontend stages before declaring ``too_weak``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence

import numpy as np

DEFAULT_LNA_STEPS = tuple(range(0, 41, 8))    # HackRF: 0..40 dB in 8 dB steps
DEFAULT_VGA_STEPS = tuple(range(0, 63, 2))    # HackRF: 0..62 dB in 2 dB steps
# R820T tuner gains reported by librtlsdr, in dB -- the legal values for a
# typical RTL-SDR. A single knob: it is a frontend stage with no separate VGA.
DEFAULT_RTLSDR_GAIN_STEPS = (
    0.0, 0.9, 1.4, 2.7, 3.7, 7.7, 8.7, 12.5, 14.4, 15.7, 16.6, 19.7, 20.7,
    22.9, 25.4, 28.0, 29.7, 32.8, 33.8, 36.4, 37.2, 38.6, 40.2, 42.1, 43.4,
    43.9, 44.5, 48.0, 49.6)


def peak_counts(iq: Any, full_scale: float = 128.0) -> float:
    """Peak per-component ADC utilization of a normalized capture, in counts.

    Per component -- max(|I|, |Q|) -- because I and Q are separate converters
    and each clips on its own; the complex magnitude can read above full
    scale, which no converter can produce. ``full_scale`` matches the
    loader's normalization (``load_iq`` divides int8 by 128).
    """
    iq = np.asarray(iq)
    if iq.size == 0:
        return 0.0
    return float(max(np.max(np.abs(iq.real)),
                     np.max(np.abs(iq.imag)))) * float(full_scale)


# Before a front end is scored, the level stage is raised until the ADC sees
# at least this many counts (of 128): below it, 8-bit quantization noise
# rather than the front end decides the score. Bench data in the module
# docstring; the pilot stopped improving with VGA above ~10-20 counts.
SCORE_MIN_COUNTS = 20.0


def _snap(value: float, steps: Sequence[Any]) -> Any:
    return min(steps, key=lambda s: abs(s - value))


# ==========================================================================
# The device abstraction: a radio's gain as named stages.
# ==========================================================================
@dataclass(frozen=True)
class GainStage:
    """One gain control on a radio.

    name:    the key the probe expects (e.g. "lna", "vga", "amp", "gain").
    steps:   the legal settings, ascending by gain (device values -- ints/floats
             of dB, or booleans for an on/off amp).
    role:    "frontend" (improves SNR) or "level" (sets ADC level after SNR).
    db:      value -> dB weight, used to rank "less gain" on ties and to size
             level moves. Defaults to float(value); an on/off amp passes its
             own (e.g. 14 dB when True).
    default: the value used when this stage is NOT chosen by a quality sweep
             (no quality metric available). None means the lowest step.
    """

    name: str
    steps: tuple[Any, ...]
    role: str
    db: Callable[..., float] = float
    default: object = None

    def __post_init__(self) -> None:
        if self.role not in ("frontend", "level"):
            raise ValueError(f"role must be 'frontend' or 'level', got {self.role!r}")
        if not self.steps:
            raise ValueError(f"stage {self.name!r} has no steps")

    def default_value(self) -> Any:
        """The setting used when no quality sweep picks this stage: ``default``
        if given, otherwise the lowest step."""
        return self.steps[0] if self.default is None else self.default

    def min_gap(self) -> float:
        """Smallest positive spacing between consecutive numeric steps."""
        nums = [s for s in self.steps if isinstance(s, (int, float))
                and not isinstance(s, bool)]
        gaps = [b - a for a, b in zip(nums, nums[1:], strict=False) if b > a]
        return min(gaps) if gaps else 1.0


class GainModel:
    """A radio's gain, as an ordered set of :class:`GainStage`.

    Frontend stages are swept for SNR; the last level stage (or, if there is
    none, the last frontend stage) is walked for ADC level. Escalation on
    clip/too-weak steps the remaining frontend stages in declared order, so
    put the cheaper-to-change stage first (LNA before amp).
    """

    def __init__(self, stages: Sequence[GainStage]) -> None:
        self.stages = tuple(stages)
        if not self.stages:
            raise ValueError("a GainModel needs at least one stage")
        self.frontend = tuple(s for s in self.stages if s.role == "frontend")
        self.level = tuple(s for s in self.stages if s.role == "level")

    def by_name(self, name: str) -> GainStage:
        """Return the :class:`GainStage` called ``name``; ``KeyError`` if absent."""
        for s in self.stages:
            if s.name == name:
                return s
        raise KeyError(name)

    def min_settings(self) -> dict[str, Any]:
        """Every stage at its lowest step, as a ``{name: value}`` dict."""
        return {s.name: s.steps[0] for s in self.stages}

    def default_frontend(self) -> dict[str, Any]:
        """Each frontend stage at its :meth:`GainStage.default_value`, as a dict."""
        return {s.name: s.default_value() for s in self.frontend}

    def frontend_grid(self) -> Iterator[dict[str, Any]]:
        """Every combination of frontend stage settings, as dicts."""
        if not self.frontend:
            yield {}
            return
        names = [s.name for s in self.frontend]
        for combo in itertools.product(*(s.steps for s in self.frontend)):
            yield dict(zip(names, combo, strict=True))

    def frontend_db(self, combo: dict[str, Any]) -> float:
        """Total frontend gain in dB for a ``{name: value}`` combo (stages not
        in ``combo`` contribute nothing)."""
        return sum(s.db(combo[s.name]) for s in self.frontend if s.name in combo)

    def level_stage(self) -> GainStage:
        """The stage walked for ADC level: the last level stage, or -- when the
        radio has none -- the last frontend stage (one knob does both)."""
        return self.level[-1] if self.level else self.frontend[-1]


def hackrf_gain_model(
    lna_steps: Sequence[int] = DEFAULT_LNA_STEPS,
    vga_steps: Sequence[int] = DEFAULT_VGA_STEPS,
    *,
    use_amp: bool = True,
) -> GainModel:
    """The HackRF One: LNA + optional +14 dB amp (frontend) and VGA (level)."""
    lna = tuple(sorted(lna_steps))
    vga = tuple(sorted(vga_steps))
    stages = [GainStage("lna", lna, "frontend",
                        default=lna[min(2, len(lna) - 1)])]   # legacy start
    if use_amp:
        stages.append(GainStage("amp", (False, True), "frontend",
                                db=lambda v: 14.0 if v else 0.0, default=False))
    stages.append(GainStage("vga", vga, "level"))
    return GainModel(stages)


def rtlsdr_gain_model(gain_steps: Sequence[float] = DEFAULT_RTLSDR_GAIN_STEPS) -> GainModel:
    """An RTL-SDR: a SINGLE tuner-gain knob, no separate level stage.

    One frontend stage means stage 1 picks the SNR-best gain and stage 2 then
    nudges that SAME knob for level -- the honest behavior for a radio that
    cannot set SNR and level independently.
    """
    g = tuple(sorted(gain_steps))
    mid = g[len(g) // 2]
    return GainModel([GainStage("gain", g, "frontend", default=mid)])


# ==========================================================================
# The general engine.
# ==========================================================================
def search_gain_model(
    probe: Callable[[dict[str, Any]], Any],
    model: GainModel,
    *,
    quality: Callable[[Any], float | None] | None = None,
    target: tuple[float, float] = (45.0, 110.0),
    clip: float = 120.0,
    full_scale: float = 128.0,
    max_level_probes: int = 14,
    min_quality_db: float = 3.0,
) -> dict[str, Any]:
    """Find gain settings for a usable capture on any radio. Returns a dict.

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
    """
    lo, hi = target
    probes: list = []
    score_lo = min(SCORE_MIN_COUNTS, lo)

    def take(settings: dict[str, Any]) -> tuple[Any, float]:
        iq = probe(settings)
        c = peak_counts(iq, full_scale)
        probes.append((dict(settings), round(c, 1)))
        return iq, c

    settings = model.min_settings()
    lvl = model.level_stage()
    steps = lvl.steps
    min_step = lvl.min_gap()
    # frontend stages we may escalate through (never the level knob itself)
    escalate = [s for s in model.frontend if s.name != lvl.name]

    def move(cur: Any, target_db: float, direction: int) -> Any:
        """Snap target_db to the grid, but never stay put: if snapping lands
        back on `cur`, take the next grid step in `direction`. On a
        non-uniform grid (the R820T's 0.5 dB steps near the bottom, 4 dB
        steps elsewhere) a step sized from the GLOBAL minimum gap can be
        smaller than the local gap, and the walk used to snap back to the
        same value and probe it until the budget ran out."""
        new = _snap(min(steps[-1], max(steps[0], target_db)), steps)
        if new == cur:
            idx = steps.index(cur) + direction
            if 0 <= idx < len(steps):
                new = steps[idx]
        return new

    aim = float(np.sqrt(score_lo * min(hi, clip)))   # mid-window, in dB terms

    def driven(s: dict[str, Any]) -> tuple[Any, float] | None:
        """Probe front end `s` with the level stage moved until the ADC sees
        at least score_lo counts (or the level stage is at its maximum), so
        the quality score measures the front end, not ADC quantization. At
        most 3 probes. None if it clips even at the minimum level."""
        iq, c = None, 0.0
        for _ in range(3):
            iq, c = take(s)
            cur = s[lvl.name]
            if c >= clip:
                if cur == steps[0]:
                    return None
                s[lvl.name] = move(cur, cur - max(min_step, 20 * np.log10(c / aim)), -1)
            elif c < score_lo and cur < steps[-1]:
                s[lvl.name] = move(cur, cur + max(min_step,
                                                  20 * np.log10(aim / max(c, 0.5))), +1)
            else:
                return iq, c
        return (iq, c) if c < clip else None

    # ---- stage 1: choose the front end by measured signal quality --------
    best_q = None
    best_level = None
    if quality is not None and model.frontend:
        best = None                                  # (q, -db, combo, level)
        guess = None          # total gain (dB) that drove the last combo
        for combo in model.frontend_grid():
            s = dict(settings)
            s.update(combo)
            if lvl.role != "frontend":
                # The level knob is a SEPARATE stage: score with the ADC
                # driven. (On a one-knob radio the level stage IS the
                # frontend stage being swept; it is scored as is.) Start
                # from the level that drove the previous combo, shifted by
                # the front-end difference: total gain sets the level, so
                # this usually lands in one probe.
                if guess is None:
                    s[lvl.name] = steps[len(steps) // 3]
                else:
                    s[lvl.name] = _snap(min(steps[-1], max(steps[0],
                                        guess - model.frontend_db(combo))), steps)
                got = driven(s)
                if got is None:
                    continue                         # clips at min level
                iq, c = got
                if c >= score_lo:
                    guess = model.frontend_db(combo) + lvl.db(s[lvl.name])
            else:
                iq, c = take(s)
                if c >= clip:
                    continue                         # clipping: can't score SNR
            q = quality(iq)
            if q is None:
                continue
            key = (q, -model.frontend_db(combo))
            if best is None or key > best[:2]:
                best = (q, -model.frontend_db(combo), combo, s.get(lvl.name))
        if best is not None:
            best_q = best[0]
            settings.update(best[2])
            best_level = best[3]
    else:
        settings.update(model.default_frontend())

    # ---- stage 2: walk the level stage until the level sits in the window -
    # If the level knob is a frontend stage that stage 1 just chose by SNR,
    # start the walk FROM that choice. Otherwise start from the level that
    # drove the chosen front end in stage 1 (already near the window), or
    # from the legacy 1/3 point when there was no stage 1.
    if lvl.role == "frontend" and quality is not None and model.frontend:
        pass                                         # keep the SNR-chosen value
    elif best_level is not None:
        settings[lvl.name] = best_level
    else:
        settings[lvl.name] = steps[len(steps) // 3]

    def step_down_frontend() -> bool:
        for s in escalate:
            cur = settings[s.name]
            idx = s.steps.index(cur)
            if idx > 0:
                settings[s.name] = s.steps[idx - 1]
                return True
        return False

    def step_up_frontend() -> bool:
        for s in escalate:
            cur = settings[s.name]
            idx = s.steps.index(cur)
            if idx < len(s.steps) - 1:
                settings[s.name] = s.steps[idx + 1]
                return True
        return False

    # The probe that ends up closest to the window is what gets reported,
    # with ITS counts -- not the last probe's counts against the NEXT
    # proposed (never-probed) settings, which is what a budget-exhausted walk
    # used to return when two adjacent steps straddled the window.
    def total_db(s: dict[str, Any]) -> float:
        return (model.frontend_db(s)
                + (lvl.db(s[lvl.name]) if lvl.role != "frontend" else 0.0))

    def rank(c: float, s: dict[str, Any]) -> tuple[float, float]:
        """Lower is better. Distance from the window first; among equals, the
        setting the verdict calls for -- too weak: the most gain we tried
        (so the report says "even at THIS it was empty"); too strong: the
        least."""
        dist = 0.0 if lo <= c <= hi else (lo - c if c < lo else c - hi)
        tie = -total_db(s) if c < lo else total_db(s)
        return (dist, tie)

    counts = 0.0
    best_probe = None                                # (rank, settings, counts)
    status = "ok"
    for _ in range(max_level_probes):
        _, counts = take(settings)
        r = rank(counts, settings)
        if best_probe is None or r < best_probe[0]:
            best_probe = (r, dict(settings), counts)
        cur = settings[lvl.name]
        if lo <= counts <= hi:
            break
        if counts >= clip:
            if cur > steps[0]:
                settings[lvl.name] = move(cur, cur - 6.0, -1)
            elif step_down_frontend():
                settings[lvl.name] = steps[0]
            else:
                status = "clipping"
                break
        elif counts < lo:
            if cur < steps[-1]:
                deficit_db = 20 * np.log10(max(lo, 1.0) / max(counts, 0.5))
                settings[lvl.name] = move(cur, cur + max(min_step, deficit_db), +1)
            elif quality is None and step_up_frontend():
                settings[lvl.name] = steps[len(steps) // 3]
            else:
                status = "too_weak"
                break
        else:                                        # above window, below clip
            if cur > steps[0]:
                settings[lvl.name] = move(cur, cur - min_step, -1)
            elif step_down_frontend():
                settings[lvl.name] = steps[0]
            else:
                status = "clipping"
                break

    if best_probe is not None and not (lo <= counts <= hi):
        # we did not end inside the window: report the best probe we DID take
        _, settings, counts = best_probe
    if status == "ok" and not (lo <= counts <= hi):
        # probe budget exhausted: report honestly rather than pretending
        status = "too_weak" if counts < lo else "clipping"
    if (status == "ok" and quality is not None and best_q is not None
            and best_q < min_quality_db):
        # level converged, but the best front end never saw a signal: the
        # window is filled with amplified noise, and saying "ok" here is
        # exactly the failure mode this module exists to prevent.
        status = "too_weak"

    return {"settings": settings, "counts": round(counts, 1),
            "quality_db": None if best_q is None else round(best_q, 1),
            "status": status, "probes": probes}


# ==========================================================================
# The HackRF specialization (backward-compatible public API).
# ==========================================================================
def search_gain(
    probe: Callable[..., Any],
    *,
    lna_steps: Sequence[int] = DEFAULT_LNA_STEPS,
    vga_steps: Sequence[int] = DEFAULT_VGA_STEPS,
    use_amp: bool = True,
    quality: Callable[[Any], float | None] | None = None,
    target: tuple[float, float] = (45.0, 110.0),
    clip: float = 120.0,
    full_scale: float = 128.0,
    max_level_probes: int = 14,
    min_quality_db: float = 3.0,
) -> dict[str, Any]:
    """Find (lna, vga, amp) for a usable HackRF capture. Returns a result dict.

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
    """
    model = hackrf_gain_model(lna_steps, vga_steps, use_amp=use_amp)

    def probe_settings(s: dict[str, Any]) -> Any:
        return probe(s["lna"], s["vga"], s.get("amp", False))

    res = search_gain_model(
        probe_settings, model, quality=quality, target=target, clip=clip,
        full_scale=full_scale, max_level_probes=max_level_probes,
        min_quality_db=min_quality_db)

    s = res["settings"]
    probes = [(ps["lna"], ps["vga"], ps.get("amp", False), c)
              for ps, c in res["probes"]]
    return {"lna": s["lna"], "vga": s["vga"], "amp": bool(s.get("amp", False)),
            "counts": res["counts"], "quality_db": res["quality_db"],
            "status": res["status"], "probes": probes}
