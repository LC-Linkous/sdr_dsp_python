"""Fetch the large raw captures, which are not in this repository's git.

`sample_data/hackrf_one/` holds SigMF sidecars for two 80 MB ci8 captures.
The payloads are the same recordings that hackrfpy keeps in its own
repository (`hackrfpy/tests/fm_reference/`), so they are downloaded from
there, pinned to a tag, rather than stored twice. Keeping 160 MB of binaries
out of this repository keeps every clone of it small (see
sample_data/README.md). This script downloads each payload next to its
sidecar and verifies it against the `sdr_dsp:sha256` the sidecar already
carries, so a truncated, substituted or changed file cannot pass. A payload
that is present and verifies is left alone.

Usage (from sdr_dsp/):
    uv run python tools/fetch_sample_data.py                 # everything in hackrf_one/
    uv run python tools/fetch_sample_data.py --only fm_98.1MHz_8Msps
    uv run python tools/fetch_sample_data.py --ref V1.3.0    # another hackrfpy tag/commit
    uv run python tools/fetch_sample_data.py --base-url file:///mnt/mirror/   # any URL prefix
    uv run python tools/fetch_sample_data.py --check         # verify only, download nothing

Exit status 0 when every requested payload is present and verified, 1 otherwise.
Standard library only: no requests, no hackrfpy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLE_DIR = HERE.parent / "sample_data" / "hackrf_one"

# Where the payloads live: hackrfpy's repository, at a fixed tag. V1.3.0
# (commit fe5c96f) holds byte-identical copies of both captures; the sidecars'
# sha256 values are checked on every download, so even if the tag were moved,
# a changed file would be refused rather than installed.
SOURCE_REPO = "LC-Linkous/hackRF_python"
SOURCE_DIR = "hackrfpy/tests/fm_reference"
DEFAULT_REF = "V1.3.0"
SOURCE_URL = "https://raw.githubusercontent.com/{repo}/{ref}/{path}/"


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sidecars(sample_dir: Path, only: str | None = None) -> list[Path]:
    metas = sorted(sample_dir.glob("*.sigmf-meta"))
    if only is not None:
        metas = [m for m in metas if m.stem == only]
        if not metas:
            raise SystemExit(f"no sidecar named {only}.sigmf-meta in {sample_dir}")
    return metas


class FetchError(Exception):
    """One capture could not be fetched; the run reports it and moves on."""


def expected_sha(meta_path: Path) -> str:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    sha = meta.get("global", {}).get("sdr_dsp:sha256")
    if not sha:
        raise FetchError("no sdr_dsp:sha256 in the sidecar; cannot verify a "
                         "download, refusing to fetch blind")
    return sha.lower()


def verify(payload: Path, sha: str) -> bool:
    return payload.exists() and sha256_of(payload) == sha


def download(url: str, dest: Path, sha: str, quiet: bool = False) -> None:
    """Stream url into dest via a temp file; verify before moving into place."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=dest.name + ".part-")
    tmp = Path(tmp_name)
    try:
        # The temp file's descriptor is wrapped BEFORE the URL is opened, so a
        # failed urlopen (missing asset, no network) still closes it. Opening
        # the URL first leaked the descriptor on failure, and Windows refuses
        # to unlink an open file, so the cleanup below raised PermissionError.
        with open(tmp_fd, "wb") as out, urllib.request.urlopen(url) as resp:
            total = resp.headers.get("Content-Length")
            total = int(total) if total else None
            done = 0
            while True:
                block = resp.read(1 << 20)
                if not block:
                    break
                out.write(block)
                done += len(block)
                if not quiet and total:
                    sys.stderr.write(f"\r  {dest.name}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB")
            if not quiet and total:
                sys.stderr.write("\n")
        got = sha256_of(tmp)
        if got != sha:
            raise FetchError(f"sha256 mismatch after download\n"
                             f"  expected {sha}\n  got      {got}\n"
                             "  (wrong --ref, or the file changed at the source); "
                             "nothing installed")
        # mkstemp makes the temp file private (0600); give the installed
        # payload ordinary read permissions like any other file in the clone
        tmp.chmod(0o644)
        shutil.move(str(tmp), str(dest))
    finally:
        if tmp.exists():
            tmp.unlink()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref", default=DEFAULT_REF,
                    help=f"hackrfpy tag or commit to download from (default {DEFAULT_REF})")
    ap.add_argument("--base-url", default=None,
                    help="URL prefix the payload file names are appended to; "
                         "overrides --ref (any scheme urllib accepts, incl. file://)")
    ap.add_argument("--only", default=None, metavar="STEM",
                    help="fetch one capture by sidecar stem, e.g. fm_98.1MHz_8Msps")
    ap.add_argument("--sample-dir", type=Path, default=SAMPLE_DIR,
                    help="directory holding the sidecars (default sample_data/hackrf_one)")
    ap.add_argument("--check", action="store_true",
                    help="verify what is present; download nothing")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args(argv)

    base = args.base_url or SOURCE_URL.format(repo=SOURCE_REPO, ref=args.ref, path=SOURCE_DIR)
    if not base.endswith("/"):
        base += "/"

    # Each capture is handled on its own: one bad sidecar or failed download
    # is reported and counted, and the rest of the run still goes ahead.
    failures = 0
    for meta in sidecars(args.sample_dir, args.only):
        payload = meta.with_suffix(".iq")
        try:
            sha = expected_sha(meta)
        except (FetchError, ValueError) as exc:
            print(f"FAILED    {payload.name}: {meta.name}: {exc}")
            failures += 1
            continue
        if verify(payload, sha):
            if not args.quiet:
                print(f"ok        {payload.name}")
            continue
        if payload.exists():
            print(f"BAD       {payload.name}: present but sha256 does not match the sidecar"
                  + ("" if args.check else "; re-downloading"))
        elif not args.quiet:
            print(f"missing   {payload.name}")
        if args.check:
            failures += 1
            continue
        url = base + payload.name
        try:
            download(url, payload, sha, quiet=args.quiet)
        except urllib.error.URLError as exc:
            print(f"FAILED    {payload.name}: {exc.reason} ({url})")
            failures += 1
            continue
        except (FetchError, OSError) as exc:
            print(f"FAILED    {payload.name}: {exc}")
            failures += 1
            continue
        print(f"fetched   {payload.name}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
