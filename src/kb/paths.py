"""Environment-aware path resolution.

Detects Kaggle vs local automatically so you never hand-edit paths when
switching machines. Everything funnels through ``Paths`` which is built from
the config dict.

Kaggle layout:
    input  ->  /kaggle/input/<dataset-slug>/...
    output ->  /kaggle/working/artifacts/phase1/...

Local layout:
    input  ->  <repo>/WixQA/...
    output ->  <repo>/artifacts/phase1/...
"""

from __future__ import annotations

import os
from pathlib import Path


def on_kaggle() -> bool:
    """True when running inside a Kaggle notebook/kernel."""
    return os.path.exists("/kaggle") or "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def project_root() -> Path:
    """Repo root = two levels up from this file (src/kb/paths.py -> repo)."""
    return Path(__file__).resolve().parents[3]


def resolve_input_dir(dataset_dir: str | None = None) -> Path:
    """Where the WixQA dataset lives.

    Priority: explicit arg > env var WIXQA_DIR > Kaggle input scan > local repo.
    """
    if dataset_dir:
        return Path(dataset_dir)
    if os.environ.get("WIXQA_DIR"):
        return Path(os.environ["WIXQA_DIR"])
    if on_kaggle():
        # Scan the mounted datasets for the one containing the KB corpus.
        base = Path("/kaggle/input")
        for cand in base.glob("**/wix_kb_corpus"):
            return cand.parent
        # fall back to first mounted dataset dir
        for cand in base.iterdir():
            if cand.is_dir():
                return cand
    return project_root() / "WixQA"


def resolve_output_root(root_relpath: str) -> Path:
    """Where artifacts get written (persisted on Kaggle).

    KB_OUTPUT_ROOT overrides the location entirely, e.g. to redirect a run's
    outputs to a scratch dir without editing the config.
    """
    override = os.environ.get("KB_OUTPUT_ROOT")
    if override:
        return Path(override)
    if on_kaggle():
        return Path("/kaggle/working") / root_relpath
    return project_root() / root_relpath


class Paths:
    """Concrete, fully-resolved paths for a Phase 1 run."""

    def __init__(self, config: dict, dataset_dir: str | None = None):
        out = config["output"]
        self.input_dir = resolve_input_dir(dataset_dir)
        self.kb_corpus = self.input_dir / config["input"]["kb_corpus_relpath"]

        self.out_root = resolve_output_root(out["root_relpath"])
        self.articles_raw = self.out_root / out["articles_raw"]
        self.clean_articles = self.out_root / out["clean_articles"]
        self.chunks = self.out_root / out["chunks"]
        self.chunks_metadata = self.out_root / out["chunks_metadata"]
        self.vectorstore_dir = self.out_root / out["vectorstore_dir"]
        self.graph_dir = self.out_root / out["graph_dir"]
        self.manifest = self.out_root / out["manifest"]

    def ensure_dirs(self) -> None:
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.vectorstore_dir.mkdir(parents=True, exist_ok=True)
        self.graph_dir.mkdir(parents=True, exist_ok=True)

    def __repr__(self) -> str:
        return (
            f"Paths(input_dir={self.input_dir}, out_root={self.out_root}, "
            f"kaggle={on_kaggle()})"
        )
