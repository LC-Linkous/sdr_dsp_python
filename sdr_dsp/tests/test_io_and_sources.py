"""Tests for SigMF I/O and FileSource: round-trip fidelity, ci8 decode, and
the FileSource adapter exposing rate/freq from the sidecar.
"""

import json
from pathlib import Path
import numpy as np

from sdr_dsp.io.sigmf import save_iq, load_iq
from sdr_dsp.sources import FileSource, ArraySource
from helpers.signals import tone
from sdr_dsp.io.sigmf import _meta_path
from sdr_dsp.io.sigmf import _data_path
import pytest
from sdr_dsp.io.sigmf import read_meta


def test_cf32_roundtrip_lossless(tmp_path):
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(2000)
         + 1j * rng.standard_normal(2000)).astype(np.complex64)
    save_iq(tmp_path / "p.sigmf-data", x, sample_rate=2e6, center_freq=100e6)
    back, meta = load_iq(tmp_path / "p.sigmf-meta")
    assert np.max(np.abs(x - back)) == 0.0
    assert meta["global"]["core:sample_rate"] == 2e6
    assert meta["captures"][0]["core:frequency"] == 100e6
    assert meta["global"]["core:datatype"] == "cf32_le"


def test_load_ci8_capture(tmp_path):
    # simulate a hackrfpy ci8 recording
    rng = np.random.default_rng(0)
    ci8 = rng.integers(-128, 128, 4000, dtype=np.int8)
    ci8.tofile(tmp_path / "cap.iq")
    (tmp_path / "cap.sigmf-meta").write_text(json.dumps(
        {"global": {"core:datatype": "ci8", "core:sample_rate": 2_000_000.0},
         "captures": [{"core:frequency": 96_900_000.0}]}))
    iq, meta = load_iq(tmp_path / "cap.iq")
    assert iq.dtype == np.complex64
    assert len(iq) == 2000
    assert iq.real.min() >= -1.0 and iq.real.max() < 1.0   # normalized


def test_filesource_exposes_metadata(tmp_path):
    x = np.ones(1000, dtype=np.complex64)
    save_iq(tmp_path / "s.sigmf-data", x, sample_rate=8e6, center_freq=433.9e6)
    fs = FileSource(tmp_path / "s.sigmf-meta")
    assert fs.sample_rate == 8e6
    assert fs.center_freq == 433.9e6
    assert len(fs) == 1000


def test_arraysource_protocol():
    x = np.ones(5000, dtype=np.complex64)
    s = ArraySource(x, sample_rate=1e6, center_freq=100e6, block_size=1000)
    assert s.sample_rate == 1e6
    assert sum(len(b) for b in s.blocks()) == 5000


def test_sources_satisfy_protocol():
    # FileSource and ArraySource must actually satisfy the runtime-checkable
    # IQSource protocol -- this is the contract the DSP core relies on.
    from sdr_dsp.sources import IQSource
    a = ArraySource(np.ones(100, dtype=np.complex64), sample_rate=1e6)
    assert isinstance(a, IQSource)
    sample = Path(__file__).resolve().parent.parent / "sample_data" / "fm_2Msps.iq"
    assert isinstance(FileSource(sample), IQSource)


def test_filesource_blocks_reassemble_exactly(tmp_path):
    # blocks() must lose no samples at boundaries, even when block_size doesn't
    # divide the length evenly.
    x = (np.arange(10_007) + 1j * np.arange(10_007)).astype(np.complex64)
    save_iq(tmp_path / "r.sigmf-data", x, sample_rate=2e6)
    fs = FileSource(tmp_path / "r.sigmf-meta", block_size=1000)
    rebuilt = np.concatenate(list(fs.blocks()))
    assert len(rebuilt) == len(x)
    assert np.array_equal(rebuilt, x)


# -- path handling and range edges (second audit) ----------------------------

def test_save_iq_keeps_dotted_stems_intact(tmp_path):
    # pathlib treats everything after the LAST dot as the suffix, so two chained
    # with_suffix calls turned "fm_98.1MHz_8Msps.iq" into "fm_98.sigmf-data" --
    # the project's own file names have dots, and a neighbouring recording
    # could share the shortened name. Every form must round-trip.
    iq = np.arange(8, dtype=np.complex64)
    for given, stem in (("fm_98.1MHz_8Msps.iq", "fm_98.1MHz_8Msps"),
                        ("fm_98.1MHz_8Msps", "fm_98.1MHz_8Msps"),
                        ("plain.iq", "plain"), ("a.b.c.sigmf-data", "a.b.c")):
        save_iq(tmp_path / given, iq, 2e6)
        assert (tmp_path / f"{stem}.sigmf-data").exists(), given
        assert (tmp_path / f"{stem}.sigmf-meta").exists(), given
        back, _ = load_iq(tmp_path / given)
        np.testing.assert_array_equal(back, iq)


def test_load_iq_offset_past_end_is_empty_not_an_error(tmp_path):
    save_iq(tmp_path / "x.iq", np.ones(100, dtype=np.complex64), 2e6)
    assert load_iq(tmp_path / "x.iq", offset_samples=1000)[0].size == 0
    assert load_iq(tmp_path / "x.iq", offset_samples=1000, count=10)[0].size == 0
    assert load_iq(tmp_path / "x.iq", offset_samples=100)[0].size == 0     # exactly at the end
    assert load_iq(tmp_path / "x.iq", offset_samples=99)[0].size == 1
    import pytest
    with pytest.raises(ValueError, match="offset_samples"):
        load_iq(tmp_path / "x.iq", offset_samples=-1)
    src = FileSource(tmp_path / "x.iq", offset_samples=1000)
    assert list(src.blocks()) == [] and len(src) == 0


def test_file_source_read_respects_count(tmp_path):
    save_iq(tmp_path / "x.iq", np.arange(300, dtype=np.complex64), 2e6)
    src = FileSource(tmp_path / "x.iq", count=50, offset_samples=200)
    assert len(src) == 50
    got = src.read(1000)
    assert len(got) == 50 and got[0] == 200 and got[-1] == 249
    assert len(src.read(10)) == 10
    assert src.read(0).size == 0


FS = 1_000_000.0


def test_arraysource_read_truncates():
    src = ArraySource(np.arange(10, dtype=np.complex64), FS)
    assert len(src.read(4)) == 4
    assert len(src.read(100)) == 10


def test_filesource_repr_and_short_tail(tmp_path):
    iq = tone(1e3, FS, 1000)
    save_iq(tmp_path / "r.iq", iq, FS, center_freq=100e6)
    src = FileSource(tmp_path / "r.sigmf-meta", block_size=300)
    text = repr(src)
    assert "1000 samples" in text and "1 Msps" in text and "100 MHz" in text
    blocks = list(src.blocks())
    assert [len(b) for b in blocks] == [300, 300, 300, 100]
    assert np.allclose(np.concatenate(blocks), iq)


def test_filesource_blocks_stop_when_file_shrinks_underneath(tmp_path):
    # n_samples is sized from the data file when the source is opened. If the
    # file is truncated afterwards (a capture being re-recorded under a live
    # reader), blocks() must stop at the data that exists rather than loop on
    # empty reads until the stale total is reached.
    iq = tone(1e3, FS, 1000)
    save_iq(tmp_path / "t.iq", iq, FS)
    src = FileSource(tmp_path / "t.sigmf-meta", block_size=300)
    assert src.n_samples == 1000
    data = tmp_path / "t.sigmf-data"
    data.write_bytes(data.read_bytes()[: 400 * 8])  # keep 400 cf32 samples
    got = sum(len(b) for b in src.blocks())
    assert got == 400


def test_meta_path_resolution(tmp_path):
    stem = tmp_path / "rec"
    assert _meta_path(stem.with_suffix(".sigmf-meta")) == stem.with_suffix(".sigmf-meta")
    assert _meta_path(stem.with_suffix(".iq")) == stem.with_suffix(".sigmf-meta")
    assert _meta_path(stem.with_suffix(".sigmf-data")) == stem.with_suffix(".sigmf-meta")
    # any other suffix: same stem, meta extension
    assert _meta_path(stem.with_suffix(".bin")) == stem.with_suffix(".sigmf-meta")


def test_data_path_from_meta_prefers_existing_sibling(tmp_path):
    stem = tmp_path / "rec"
    meta = stem.with_suffix(".sigmf-meta")
    # nothing on disk: the canonical .sigmf-data name is returned anyway
    assert _data_path(meta) == stem.with_suffix(".sigmf-data")
    # an .iq sibling exists and .sigmf-data does not: .iq wins
    stem.with_suffix(".iq").write_bytes(b"")
    assert _data_path(meta) == stem.with_suffix(".iq")


def test_data_path_from_missing_data_name_falls_back(tmp_path):
    stem = tmp_path / "rec"
    # asked for rec.iq, only rec.sigmf-data exists -> use it (save_iq writes
    # .sigmf-data even when handed an .iq name)
    stem.with_suffix(".sigmf-data").write_bytes(b"")
    assert _data_path(stem.with_suffix(".iq")) == stem.with_suffix(".sigmf-data")
    # neither exists: hand back what was asked for and let the caller fail
    missing = tmp_path / "nothing.iq"
    assert _data_path(missing) == missing


def test_load_iq_rejects_unknown_datatype(tmp_path):
    stem = tmp_path / "odd"
    stem.with_suffix(".sigmf-data").write_bytes(b"\x00" * 16)
    stem.with_suffix(".sigmf-meta").write_text(json.dumps({
        "global": {"core:datatype": "cu4", "core:sample_rate": FS},
        "captures": [{"core:sample_start": 0}],
        "annotations": [],
    }))
    with pytest.raises(ValueError, match="unsupported SigMF datatype"):
        load_iq(stem.with_suffix(".sigmf-meta"))


def test_load_iq_real_datatype_promotes_to_complex(tmp_path):
    stem = tmp_path / "real"
    samples = np.array([1.0, -0.5, 0.25, 0.0], dtype=np.float32)
    samples.tofile(stem.with_suffix(".sigmf-data"))
    stem.with_suffix(".sigmf-meta").write_text(json.dumps({
        "global": {"core:datatype": "rf32_le", "core:sample_rate": FS},
        "captures": [{"core:sample_start": 0}],
        "annotations": [],
    }))
    iq, meta = load_iq(stem.with_suffix(".sigmf-meta"))
    assert iq.dtype == np.complex64 and len(iq) == 4
    assert np.allclose(iq.real, samples) and np.all(iq.imag == 0)


def test_save_iq_extra_global_is_merged(tmp_path):
    iq = np.zeros(8, dtype=np.complex64)
    save_iq(tmp_path / "x.iq", iq, FS, extra_global={"core:author": "test",
                                                     "core:description": "d"})
    meta = read_meta(tmp_path / "x.sigmf-meta")
    assert meta["global"]["core:author"] == "test"
    assert meta["global"]["core:datatype"] == "cf32_le"      # defaults kept


def test_iq_info_rejects_unknown_datatype(tmp_path):
    from sdr_dsp.io.sigmf import iq_info
    stem = tmp_path / "odd2"
    stem.with_suffix(".sigmf-data").write_bytes(b"\x00" * 16)
    stem.with_suffix(".sigmf-meta").write_text(json.dumps({
        "global": {"core:datatype": "cu4", "core:sample_rate": FS},
        "captures": [{"core:sample_start": 0}],
        "annotations": [],
    }))
    with pytest.raises(ValueError, match="unsupported SigMF datatype"):
        iq_info(stem.with_suffix(".sigmf-meta"))
