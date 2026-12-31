"""Where each stage reads and writes inside a run directory."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pandas as pd

from .audit import load_manifest
from .config import Cfg
from .splits import IMPORT_RECORD, check_import_record


class RunPaths:
    """All paths of one run. Stages only talk to each other through these files.

    The audit, the real-only classifier and the trained generators are shared.
    Everything that depends on *which* generator and settings are used
    (``augment.variant``) gets its own folders, so a second generator can be
    compared inside the same run directory without overwriting the first.
    """

    def __init__(self, cfg: Cfg) -> None:
        self.root = Path(cfg.run_dir)
        self.joints = [str(j) for j in cfg.data.joints]
        variant = str(cfg.augment.variant or "")
        suffix = f"_{variant}" if variant else ""
        # --- shared by every variant
        self.manifest = self.root / "manifest.csv"
        # Present only when the split was imported from outside (`import-split`) instead of dealt by `audit`.
        self.split_import = self.root / IMPORT_RECORD
        self.audit_json = self.root / "audit.json"
        self.audit_md = self.root / "audit.md"
        self.classifier = self.root / "classifier_real"            # real-only reference classifier
        self.diffusion = self.root / "diffusion"
        self.cvae = self.root / "cvae"
        self.bilevel = self.root / "bilevel"
        self.visit_probe = self.root / "visit_probe"
        self.unlock_log = self.root / "test_unlock_log.json"       # every opening of the test split, all variants
        # --- one set per variant
        self.tune = self.root / f"tune{suffix}"                    # edit-setting search (validation only)
        self.synthetic = self.root / f"synthetic{suffix}"          # edits of TRAIN sources, for augmentation
        self.downstream = self.root / f"downstream{suffix}"        # the augmentation comparison
        self.evaluation = self.root / f"evaluation{suffix}"        # edit quality on validation sources
        self.rating = self.root / f"rating{suffix}"                # blinded rating packet
        self.decisions = self.root / f"decisions{suffix}.json"     # frozen before the test split is opened
        self.test = self.root / f"test{suffix}"

    def manifest_digest(self) -> str:
        """SHA-256 of the manifest that is on disk right now (what a reader compares an artifact with)."""
        return hashlib.sha256(self.manifest.read_bytes()).hexdigest()

    def load_manifest_and_digest(self) -> tuple[pd.DataFrame, str]:
        """The manifest and the SHA-256 of the exact bytes it was parsed from.

        Anything that trains or generates loads its data through this, and records
        this digest. The file is read once, so the digest always describes the rows
        that were used, even if the file is replaced later while the job runs.

        A manifest that holds an imported split is also checked against its import
        record (``splits.check_import_record``): same bytes as were imported, and
        every joint of the imported cohort in use.
        """
        if not self.manifest.exists():
            raise FileNotFoundError(f"{self.manifest} not found: run the `audit` command first "
                                    "(or `import-split` for a split made elsewhere)")
        raw = self.manifest.read_bytes()
        manifest, digest = load_manifest(io.BytesIO(raw)), hashlib.sha256(raw).hexdigest()
        check_import_record(self.split_import, manifest, digest, self.joints)
        return manifest, digest

    def load_manifest(self) -> pd.DataFrame:
        return self.load_manifest_and_digest()[0]
