"""Regenerate the figures in docs/images/ that the README shows.

Every figure is the library's own output on real or seeded data, so the
pictures in the README are what the code actually does:

    readme_fm_station.png  the shipped FM capture: its RF spectrum, and the
                           FM composite after fm_demod (mono, pilot, stereo, RDS)
    readme_recovery.png    a QPSK signal with timing and carrier offsets, before
                           and after symbol_sync + carrier_recovery
    readme_ber.png         measured bit error rates against ber_theory

Usage (from sdr_dsp/):  uv run --extra plotting python tools/make_readme_figures.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import sdr_dsp as S
from sdr_dsp.io import load_iq

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / "docs" / "images"
SAMPLE = HERE.parent / "sample_data" / "fm_2Msps.iq"

# reference palette (light surface): categorical slots in fixed order, text inks
SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]


def _style(plt):
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 10, "legend.frameon": False,
        "legend.labelcolor": TEXT,
    })


def fm_station(plt):
    iq, meta = load_iq(str(SAMPLE))
    fs = meta["global"]["core:sample_rate"]
    f, p = S.psd(iq, fs, nfft=4096)
    ch = S.decimate(S.fir_apply(iq, S.design_lowpass(fs, 100e3)), 8)      # 250 kHz
    comp = S.fm_demod(ch, deviation_hz=75e3, sample_rate=fs / 8)
    fc, pc = S.psd(comp - np.mean(comp), fs / 8, nfft=8192)
    keep = fc >= 0
    fc, pc = fc[keep], pc[keep]

    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 6.2))
    a.plot(f / 1e3, p, color=SERIES[0], lw=1.2)
    a.axvspan(-100, 100, color=SERIES[0], alpha=0.08, lw=0)
    a.set_title("The capture: 2 MHz of spectrum around one FM station")
    a.set_xlabel("offset from 103.7 MHz (kHz)")
    a.set_ylabel("power density (dB/Hz)")
    a.set_xlim(-1000, 1000)
    a.annotate("the station (±100 kHz)", xy=(100, np.max(p) - 8), xytext=(260, np.max(p) - 6),
               color=TEXT, fontsize=9, arrowprops={"arrowstyle": "-", "color": TEXT2, "lw": 0.8})

    b.plot(fc / 1e3, pc, color=SERIES[0], lw=1.2)
    b.set_title("After fm_demod: the FM composite signal")
    b.set_xlabel("frequency (kHz)")
    b.set_ylabel("power density (dB/Hz)")
    b.set_xlim(0, 70)
    top = np.max(pc)
    for x0, x1, label in ((0, 15, "mono audio\n(L+R)"), (23, 53, "stereo difference (L−R)"),
                          (55, 59, "RDS")):
        b.axvspan(x0, x1, color=TEXT2, alpha=0.06, lw=0)
        b.text((x0 + x1) / 2, top + 4, label, ha="center", va="bottom", fontsize=9, color=TEXT)
    k = np.argmin(np.abs(fc - 19e3))
    b.annotate("19 kHz pilot", xy=(19, pc[k]), xytext=(19, top + 4), ha="center",
               va="bottom", fontsize=9, color=TEXT,
               arrowprops={"arrowstyle": "-", "color": TEXT2, "lw": 0.8})
    b.set_ylim(None, top + 14)
    fig.tight_layout(h_pad=2.0)
    fig.savefig(OUT / "readme_fm_station.png", dpi=110)
    plt.close(fig)


def recovery(plt):
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, 8000).astype(np.uint8)
    sps = 4
    tx = S.qpsk_modulate(bits, sps, pulse_shaping=True)
    rx = S.apply_channel(tx, sample_rate=1e6, snr_db=14.0, cfo_hz=300.0, delay_samples=3, seed=1)
    mf = S.fir_apply_centered(rx, S.rrc_taps(sps))
    naive = mf[::sps][200:2200]                      # every 4th sample, no recovery
    sym = S.carrier_recovery(S.symbol_sync(mf, sps), order=4)[1200:3200]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    for ax, z, title in ((axes[0], naive, "Received: timing and carrier offset"),
                         (axes[1], sym, "After symbol_sync + carrier_recovery")):
        z = z / np.sqrt(np.mean(np.abs(z) ** 2))
        ax.scatter(z.real, z.imag, s=7, color=SERIES[0], alpha=0.35, lw=0)
        ax.set_title(title, fontsize=11)
        ax.set_aspect("equal")
        ax.set_xlim(-1.8, 1.8)
        ax.set_ylim(-1.8, 1.8)
        ax.set_xlabel("in-phase (I)")
        ax.axhline(0, color=GRID, lw=1, zorder=0)
        ax.axvline(0, color=GRID, lw=1, zorder=0)
    axes[0].set_ylabel("quadrature (Q)")
    fig.suptitle("QPSK, 14 dB SNR, 300 Hz frequency offset", x=0.02, ha="left",
                 color=TEXT2, fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(OUT / "readme_recovery.png", dpi=110)
    plt.close(fig)


def _measure(mod, dem, k, ebn0_db, nbits, rng):
    b = rng.integers(0, 2, nbits // k * k).astype(np.uint8)
    s = np.asarray(mod(b))
    n0 = np.mean(np.abs(s) ** 2) / (k * 10 ** (ebn0_db / 10))
    r = s + np.sqrt(n0 / 2) * (rng.standard_normal(len(s)) + 1j * rng.standard_normal(len(s)))
    return float(np.mean(dem(r)[: len(b)] != b))


def ber(plt):
    rng = np.random.default_rng(3)
    schemes = [
        ("QPSK", "qpsk", 2, S.qpsk_modulate, lambda r: S.qpsk_demod(r).bits),
        ("DQPSK", "dqpsk", 2, S.dqpsk_modulate, lambda r: S.dqpsk_demod(r).bits),
        ("8-PSK", "8psk", 3, S.psk8_modulate, lambda r: S.psk8_demod(r).bits),
        ("16-QAM", "16qam", 4, S.qam16_modulate, lambda r: S.qam16_demod(r).bits),
    ]
    grid = np.linspace(0, 14, 400)
    nbits = 240_000
    # where each curve's direct label sits: (BER level, side of the curve).
    # 8-PSK and 16-QAM run within half a dB of each other, so they are
    # labelled at different heights, on opposite sides
    spots = {"QPSK": (1e-4, "right"), "DQPSK": (1e-4, "right"),
             "8-PSK": (3e-5, "left"), "16-QAM": (1e-3, "right")}
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for (label, key, k, mod, dem), color in zip(schemes, SERIES, strict=True):
        theory = S.ber_theory(key, grid)
        ax.semilogy(grid, theory, color=color, lw=2, label=label)
        # measured points only where >= 30 errors are expected: below that a
        # point scatters around the line by chance
        pts = [e for e in np.arange(0, 14, 1.0) if S.ber_theory(key, e) * nbits >= 30]
        meas = [_measure(mod, dem, k, e, nbits, rng) for e in pts]
        ax.semilogy(pts, meas, "o", color=color, ms=7, mec=SURFACE, mew=1.5)
        level, side = spots[label]
        x = float(np.interp(-np.log10(level), -np.log10(theory), grid))
        ax.text(x + (0.25 if side == "right" else -0.25), level, label, color=TEXT,
                fontsize=9, va="center", ha="left" if side == "right" else "right")
    ax.set_ylim(1e-5, 0.5)
    ax.set_xlim(0, 14.5)
    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("bit error rate")
    ax.set_title("Bit error rate: library demods (dots) against theory (lines)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "readme_ber.png", dpi=110)
    plt.close(fig)


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    OUT.mkdir(parents=True, exist_ok=True)
    fm_station(plt)
    recovery(plt)
    ber(plt)
    print(f"wrote figures to {OUT}")


if __name__ == "__main__":
    main()
