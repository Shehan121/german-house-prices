"""Download every raw data file from its original public source.

Run with::

    python -m src.download_data

Nothing in ``data/raw`` is committed to the repository. This script rebuilds it
from scratch, and writes ``data/raw/MANIFEST.json`` recording the URL, the
retrieval timestamp and a SHA-256 checksum for each file, so that any result in
the report can be traced back to a specific download.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from datetime import datetime, timezone

from src.config import RAW_DIR, SOURCES

USER_AGENT = "german-house-prices-study/1.0 (educational data science project)"
TIMEOUT = 120


def _sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(key: str, spec: dict, force: bool = False) -> dict:
    """Fetch a single source and return its manifest entry."""
    target = RAW_DIR / spec["filename"]

    if target.exists() and not force:
        print(f"  [cached] {spec['filename']}")
    else:
        print(f"  [get]    {spec['filename']} <- {spec['url'][:78]}...")
        request = urllib.request.Request(spec["url"], headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            payload = response.read()
        target.write_bytes(payload)

    return {
        "key": key,
        "title": spec["title"],
        "publisher": spec["publisher"],
        "dataset_code": spec["dataset_code"],
        "url": spec["url"],
        "landing_page": spec["landing_page"],
        "licence": spec["licence"],
        "file": spec["filename"],
        "bytes": target.stat().st_size,
        "sha256": _sha256(target),
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main(force: bool = False) -> None:
    print(f"Downloading {len(SOURCES)} sources into {RAW_DIR}")
    manifest = [download(key, spec, force=force) for key, spec in SOURCES.items()]

    manifest_path = RAW_DIR / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nWrote provenance manifest -> {manifest_path}")

    for entry in manifest:
        print(f"  {entry['file']:<32} {entry['bytes']:>9,} B  {entry['sha256'][:16]}...")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download cached files")
    main(**vars(parser.parse_args()))
