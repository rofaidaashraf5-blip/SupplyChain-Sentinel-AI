"""Central configuration for SupplyChain Sentinel AI.

All tunables come from environment variables (see .env.example) with sane
defaults so the project runs from a clean checkout with SQLite.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional dependency, loaded if present
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except Exception:  # pragma: no cover - dotenv is optional
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _path(env: str, default: str) -> Path:
    raw = os.getenv(env, default)
    p = Path(raw)
    return p if p.is_absolute() else PROJECT_ROOT / p


@dataclass(frozen=True)
class Settings:
    project_root: Path = PROJECT_ROOT
    data_raw: Path = field(default_factory=lambda: _path("DATA_RAW_DIR", "data/raw"))
    data_processed: Path = field(default_factory=lambda: _path("DATA_PROCESSED_DIR", "data/processed"))
    data_synthetic: Path = field(default_factory=lambda: _path("DATA_SYNTHETIC_DIR", "data/synthetic"))
    models_dir: Path = field(default_factory=lambda: _path("MODELS_DIR", "models"))
    docs_dir: Path = field(default_factory=lambda: _path("DOCS_DIR", "docs"))
    reports_dir: Path = field(default_factory=lambda: _path("REPORTS_DIR", "models/reports"))

    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///data/supplychain.db"))

    # --- LLM / GenAI ---
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "none").strip().lower())
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4o-mini"))
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))

    # --- risk engine ---
    risk_weights: dict = field(
        default_factory=lambda: {
            "supplier": float(os.getenv("RISK_W_SUPPLIER", "0.40")),
            "shipment": float(os.getenv("RISK_W_SHIPMENT", "0.35")),
            "inventory": float(os.getenv("RISK_W_INVENTORY", "0.25")),
        }
    )
    risk_thresholds: dict = field(
        default_factory=lambda: {
            "low": float(os.getenv("RISK_T_LOW", "0.20")),
            "medium": float(os.getenv("RISK_T_MEDIUM", "0.35")),
            "high": float(os.getenv("RISK_T_HIGH", "0.55")),
        }
    )
    random_seed: int = field(default_factory=lambda: int(os.getenv("RANDOM_SEED", "42")))

    def ensure_dirs(self) -> None:
        for p in (self.data_processed, self.data_synthetic, self.models_dir, self.docs_dir, self.reports_dir):
            p.mkdir(parents=True, exist_ok=True)

    def sqlalchemy_url(self) -> str:
        """Normalise sqlite paths so they resolve against the project root."""
        url = self.database_url
        if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
            rel = url.replace("sqlite:///", "", 1)
            p = Path(rel)
            if not p.is_absolute():
                p = self.project_root / p
            p.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{p}"
        return url


settings = Settings()
