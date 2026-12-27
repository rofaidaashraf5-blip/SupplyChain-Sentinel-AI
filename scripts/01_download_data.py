"""Download the DataCo Smart Supply Chain dataset into data/raw/.

The file is ~92 MB. Set DATACO_URL to use a different mirror.
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import hashlib
import os
import sys
from pathlib import Path

import requests

from src.utils.config import settings
from src.utils.logging import get_logger

log = get_logger("download")
URL = os.getenv(
    "DATACO_URL",
    "https://raw.githubusercontent.com/ashishpatel26/DataCo-SMART-SUPPLY-CHAIN-FOR-BIG-DATA-ANALYSIS/"
    "main/DataCoSupplyChainDataset.csv",
)
TARGET = settings.data_raw / "DataCoSupplyChainDataset.csv"


def main() -> int:
    settings.data_raw.mkdir(parents=True, exist_ok=True)
    if TARGET.exists() and TARGET.stat().st_size > 50_000_000:
        log.info("already present: %s (%.1f MB)", TARGET, TARGET.stat().st_size / 1e6)
        return 0
    log.info("downloading %s", URL)
    with requests.get(URL, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = TARGET.with_suffix(".part")
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
        tmp.rename(TARGET)
    digest = hashlib.sha256(TARGET.read_bytes()).hexdigest()[:16]
    log.info("saved %s (%.1f MB, sha256:%s...)", TARGET, TARGET.stat().st_size / 1e6, digest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
