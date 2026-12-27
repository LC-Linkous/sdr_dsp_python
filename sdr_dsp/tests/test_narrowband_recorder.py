"""examples/narrowband_recorder.py: the cut channel keeps the target where it
was, rejects a neighbour, and comes out at 25 kHz centred on --freq."""

import numpy as np
import pytest

from helpers.scripts import load_script
from sdr_dsp import psd
from sdr_dsp.io import load_iq, save_iq

nb = load_script("examples/narrowband_recorder.py", dir_on_path=True)


def test_records_the_target_and_rejects_a_neighbour(tmp_path, capsys):
    fs, center = nb.SAMPLE_RATE, 7.1e6
    n = np.arange(fs)                                    # 1 s
    target = 7.0475e6 + 700.0                            # a CW carrier, 700 Hz up
    neighbour = 7.0475e6 + 30e3                          # outside the 25 kHz channel
    iq = (0.3 * np.exp(2j * np.pi * (target - center) * n / fs)
          + 0.3 * np.exp(2j * np.pi * (neighbour - center) * n / fs)).astype(np.complex64)
    wide = tmp_path / "wide.iq"
    save_iq(wide, iq, fs, center_freq=center)
    out = tmp_path / "cw.iq"
    assert nb.main(["--file", str(wide), "--freq", "7.0475e6", "--seconds", "1",
                    "--out", str(out)]) == 0
    assert "wrote" in capsys.readouterr().out
    rec, meta = load_iq(out)
    g = meta["global"]
    assert g["core:sample_rate"] == nb.OUT_RATE == 25_000
    assert meta["captures"][0]["core:frequency"] == pytest.approx(7.0475e6)
    assert rec.size == pytest.approx(nb.OUT_RATE, rel=0.01)
    f, p = psd(rec[1000:], nb.OUT_RATE, nfft=4096, window="hann")
    assert f[np.argmax(p)] == pytest.approx(700.0, abs=nb.OUT_RATE / 4096)
    # the neighbour (aliased to 30 - 25 = 5 kHz if it got through) is gone
    near5k = np.abs(f - (30e3 - nb.OUT_RATE)) < 200
    assert p.max() - p[near5k].max() > 60


def test_refuses_a_target_outside_the_capture(tmp_path):
    wide = tmp_path / "wide.iq"
    save_iq(wide, np.zeros(1000, np.complex64), nb.SAMPLE_RATE, center_freq=7.1e6)
    with pytest.raises(SystemExit):
        nb.main(["--file", str(wide), "--freq", "14.0e6"])
