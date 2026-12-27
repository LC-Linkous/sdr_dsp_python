"""examples/noaa_weather_radio.py: the channel survey, the receive chain and
the SAME decoder, on synthesized NWR signals with known content."""

import numpy as np
import pytest

from helpers.scripts import load_script
from sdr_dsp import fm_modulate, interpolate
from sdr_dsp.io import save_iq

wx = load_script("examples/noaa_weather_radio.py", dir_on_path=True)

HEADER = "ZCZC-WXR-RWT-021111-021113+0030-3611745-KLMK/NWS-"


def same_afsk(text, sample_rate, *, preamble=16, lead_s=0.2, tail_s=0.2):
    """A SAME burst as audio: preamble bytes 0xAB, then the text, LSB first,
    phase-continuous AFSK (mark 2083.3 Hz = 1, space 1562.5 Hz = 0)."""
    data = bytes([0xAB] * preamble) + text.encode("ascii")
    bits = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")
    spb = sample_rate / wx.SAME_BAUD
    idx = (np.arange(int(bits.size * spb)) / spb).astype(int)
    f = np.where(bits[idx] == 1, wx.SAME_MARK_HZ, wx.SAME_SPACE_HZ)
    tone = np.sin(2 * np.pi * np.cumsum(f) / sample_rate)
    return np.concatenate([np.zeros(int(lead_s * sample_rate)), tone,
                           np.zeros(int(tail_s * sample_rate))])


def test_decode_same_reads_a_header_and_counts_its_repeats():
    fs = wx.AUDIO_RATE
    burst = same_afsk(HEADER, fs)
    gap = np.zeros(int(0.8 * fs))
    audio = np.concatenate([burst, gap, burst, gap, burst, gap,
                            same_afsk("NNNN", fs)])
    audio = audio + 0.2 * np.random.default_rng(1).standard_normal(audio.size)
    found = wx.decode_same(audio, fs)
    assert [e["text"] for e in found] == [HEADER, "NNNN"]
    assert found[0]["copies"] == 3 and found[1]["copies"] == 1
    # "ZCZC" starts after the 0.2 s lead-in and 16 preamble bytes
    assert found[0]["time_s"] == pytest.approx(0.2 + 16 * 8 / wx.SAME_BAUD, abs=0.004)


def test_decode_same_ignores_voice_and_finds_nothing_in_it():
    fs = wx.AUDIO_RATE
    t = np.arange(5 * fs) / fs
    rng = np.random.default_rng(2)
    voice = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) for f in (300, 1100, 1800, 2100))
    assert wx.decode_same(voice * (1 + np.sin(2 * np.pi * 3 * t)), fs) == []


def test_decode_same_refuses_a_rate_that_is_not_a_bit_multiple():
    with pytest.raises(ValueError, match="multiple of the SAME bit rate"):
        wx.decode_same(np.zeros(1000), 8000)


def test_parse_same_fields():
    f = wx.parse_same(HEADER)
    assert f["originator"] == "WXR" and f["event"] == "RWT"
    assert f["event_name"] == "Required Weekly Test"
    assert f["locations"] == ["021111", "021113"]
    assert f["valid_for"] == "00h30m" and f["issued_utc"] == "day 361, 17:45"
    assert f["sender"] == "KLMK/NWS"
    assert wx.parse_same("NNNN") is None


def _nwr_capture(path, seconds=2.0):
    """2 Msps at 162.300 MHz: a strong station on 162.475 MHz carrying a SAME
    burst over a tone, a weak one on 162.400 MHz, and noise."""
    fs_a = wx.CHANNEL_RATE
    n_a = int(seconds * fs_a)
    t = np.arange(n_a) / fs_a
    same = same_afsk(HEADER, fs_a, lead_s=0.3)
    msg = 0.3 * np.sin(2 * np.pi * 440 * t)
    k = min(same.size, n_a)
    msg[:k] += 0.6 * same[:k]
    strong = interpolate(fm_modulate(msg, fs_a, wx.DEVIATION_HZ), wx.CHANNEL_DECIM)
    weak = interpolate(fm_modulate(0.5 * np.sin(2 * np.pi * 700 * t), fs_a,
                                   wx.DEVIATION_HZ), wx.CHANNEL_DECIM)
    n = np.arange(strong.size)
    iq = (0.3 * strong * np.exp(2j * np.pi * 175e3 * n / wx.SAMPLE_RATE)
          + 0.02 * weak * np.exp(2j * np.pi * 100e3 * n / wx.SAMPLE_RATE))
    rng = np.random.default_rng(3)
    iq = iq + 0.003 * (rng.standard_normal(n.size) + 1j * rng.standard_normal(n.size))
    save_iq(path, iq.astype(np.complex64), wx.SAMPLE_RATE, center_freq=wx.CENTER_HZ)


def test_main_on_a_capture_finds_the_station_and_decodes_its_same(tmp_path, capsys):
    cap = tmp_path / "nwr.iq"
    _nwr_capture(cap)
    out = tmp_path / "wx"
    assert wx.main(["--file", str(cap), "--seconds", "2", "--out", str(out),
                    "--save-channel"]) == 0
    text = capsys.readouterr().out
    assert "162.475 MHz" in text and "<- strongest" in text.split("162.475 MHz")[1].splitlines()[0]
    assert "SAME at" in text and HEADER in text and "Required Weekly Test" in text
    audio_bytes = (tmp_path / "wx.wav").stat().st_size
    assert audio_bytes > 2 * 0.9 * wx.AUDIO_RATE * 2                 # ~2 s of 16-bit audio
    assert (tmp_path / "wx_channel.sigmf-meta").exists()


def test_channel_table_ranks_the_stations(tmp_path):
    cap = tmp_path / "nwr.iq"
    _nwr_capture(cap, seconds=0.3)
    from sdr_dsp.sources import FileSource
    table = dict(wx.channel_table(FileSource(cap).iq))
    assert table[162.475e6] > table[162.400e6] > table[162.550e6] + 10
    assert table[162.550e6] < 6                 # an empty channel is near the floor


def test_main_rejects_a_capture_at_the_wrong_tuning(tmp_path):
    cap = tmp_path / "other.iq"
    save_iq(cap, np.zeros(1000, np.complex64), 2e6, center_freq=100e6)
    with pytest.raises(SystemExit):
        wx.main(["--file", str(cap)])


def test_main_warns_about_a_barely_used_adc_and_weak_channels(tmp_path, capsys):
    cap = tmp_path / "quiet.iq"
    rng = np.random.default_rng(9)
    n = wx.SAMPLE_RATE // 2
    quiet = 0.02 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))   # ~5 counts peak
    save_iq(cap, quiet.astype(np.complex64), wx.SAMPLE_RATE, center_freq=wx.CENTER_HZ)
    assert wx.main(["--file", str(cap), "--seconds", "0.2", "--out", str(tmp_path / "q")]) == 0
    out = capsys.readouterr().out
    assert "the ADC is barely used" in out
    assert "FM needs about 10-12 dB" in out
