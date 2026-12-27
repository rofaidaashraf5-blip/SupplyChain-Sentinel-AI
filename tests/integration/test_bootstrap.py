"""Deployment bootstrap: a clean checkout must render without any manual step."""
from __future__ import annotations

import gzip

import pandas as pd
import pytest

from frontend.bootstrap import ensure_runtime
from src.utils.config import settings


def test_bootstrap_reports_a_usable_runtime():
    status = ensure_runtime()
    assert status["database"] in ("present", "expanded", "rebuilt")
    assert status["rag_index"] in ("loaded", "rebuilt")
    assert status["scored_shipments"] == "present"


def test_committed_database_archive_is_a_real_sqlite_file():
    archive = settings.project_root / "data" / "supplychain.db.gz"
    assert archive.exists(), "the deploy archive must be committed"
    with gzip.open(archive, "rb") as fh:
        assert fh.read(16).startswith(b"SQLite format 3")


def test_rag_index_rebuilds_from_the_committed_corpus():
    from src.rag.retriever import RAGIndex

    corpus = settings.models_dir / "rag_corpus.json"
    assert corpus.exists()
    idx = RAGIndex.load()
    assert idx.search("supplier risk", k=2)


def test_risk_layer_falls_back_to_committed_scores(monkeypatch):
    """If the delay model cannot be unpickled on the host, the page still shows real scores."""
    import src.models.common as common
    from src.risk import scoring

    def boom(*args, **kwargs):
        raise RuntimeError("artifact not loadable in this environment")

    monkeypatch.setattr(common, "load_artifact", boom)
    df = scoring.shipment_risk_table(days=120)
    assert not df.empty
    assert {"shipment_id", "delay_probability", "predicted_late"}.issubset(df.columns)
    assert df["delay_probability"].between(0, 1).all()
