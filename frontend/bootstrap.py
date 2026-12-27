"""First-run bootstrap so a clean deployment renders without anyone running a script.

Streamlit Community Cloud clones the repository and runs the app: there is no shell step, no
`make data`, no `make train`. This module makes the app self-sufficient:

1. Database - the SQLite file is committed gzipped (data/supplychain.db.gz, ~16 MB) and expanded
   on first start. If it is absent it is rebuilt from the committed processed tables, and only as a
   last resort from the raw download.
2. Retrieval index - rebuilt from the committed corpus if the pickled index is missing or was
   written by a different scikit-learn version.
3. Precomputed fallbacks - if a model artifact cannot be unpickled in the host environment, the
   risk layer falls back to the committed scored-shipment file instead of failing the page.

Every step is idempotent and cheap after the first run.
"""
from __future__ import annotations

import gzip
import shutil
from pathlib import Path

from src.utils.config import settings
from src.utils.logging import get_logger

log = get_logger("bootstrap")


def _db_path() -> Path:
    url = settings.sqlalchemy_url()
    return Path(url.replace("sqlite:///", ""))


def ensure_database() -> str:
    db = _db_path()
    if db.exists() and db.stat().st_size > 1_000_000:
        return "present"
    db.parent.mkdir(parents=True, exist_ok=True)
    archive = settings.project_root / "data" / "supplychain.db.gz"
    if archive.exists():
        log.info("expanding %s -> %s", archive, db)
        with gzip.open(archive, "rb") as src, open(db, "wb") as dst:
            shutil.copyfileobj(src, dst)
        return "expanded"
    # rebuild from the committed processed tables (slow path, only if the archive is missing)
    processed = settings.data_processed / "shipments.parquet"
    if processed.exists():
        from src.data.load_db import main as load_db

        log.info("no database archive - rebuilding from committed tables")
        load_db()
        return "rebuilt"
    raise RuntimeError(
        "No database found. Commit data/supplychain.db.gz or run `make data` to build one.")


def ensure_rag_index() -> str:
    from src.rag.retriever import RAGIndex

    path = settings.models_dir / "rag_index.joblib"
    try:
        if path.exists():
            RAGIndex.load()
            return "loaded"
    except Exception as exc:
        log.warning("rag index unreadable in this environment (%s) - rebuilding", exc)
    corpus = settings.models_dir / "rag_corpus.json"
    if not corpus.exists():
        return "missing-corpus"
    import json

    docs = json.loads(corpus.read_text())
    index = RAGIndex().build(docs)
    try:
        index.save()
    except Exception:  # read-only filesystem is fine, the in-memory index is what matters
        pass
    RAGIndex._bootstrapped = index  # type: ignore[attr-defined]
    return "rebuilt"


def ensure_scored_shipments() -> str:
    path = settings.models_dir / "shipment_recent_scored.csv"
    return "present" if path.exists() else "missing"


def ensure_runtime() -> dict:
    status = {
        "database": ensure_database(),
        "rag_index": ensure_rag_index(),
        "scored_shipments": ensure_scored_shipments(),
    }
    log.info("bootstrap: %s", status)
    return status
