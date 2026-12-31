"""Which manifest and which crop preparation a stored artifact was made with.

The participant split lives in the manifest. A stored artifact (a checkpoint,
a synthetic set, tuned settings) is only safe to use if it was made under the
*same* manifest:

* a model trained under another manifest may have trained on participants who
  are validation or test participants now;
* settings tuned under another manifest may have been tuned on participants who
  are test participants now.

So every artifact records the SHA-256 of the manifest it was made under, and
every reader compares that with the current manifest and raises
:class:`LeakageError` when they differ or when nothing was recorded.

Two rules keep the record truthful:

1. The hash that is written is the hash of the manifest bytes that were
   actually parsed when the data was loaded (``RunPaths.load_manifest_and_digest``),
   never a later re-read of the file. A manifest replaced while a job runs
   therefore cannot end up stamped on that job's output.
2. Nothing ever re-stamps an existing artifact. An artifact made under another
   manifest is refused; the way forward is to make it again.

Artifacts also record how crops were prepared (size, intensity mapping). A
mismatch there is not a leak, but a model would be fed pictures unlike the ones
it was trained on, so it is refused too (:class:`IncompatibleArtifactError`).
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Mapping

from .config import Cfg, to_plain

# The settings in the ``data`` section that change what a prepared crop looks like.
PREPROCESSING_KEYS = ("image_size", "intensity", "intensity_percentiles", "background_max")


class LeakageError(RuntimeError):
    """Held-out data, or an artifact made under another split, was about to be used where that is not allowed."""


class IncompatibleArtifactError(RuntimeError):
    """A stored artifact was made with settings that do not fit the current configuration."""


def preprocessing_of(cfg: Cfg) -> dict:
    """The crop-preparation settings of the current configuration."""
    return {key: to_plain(cfg.data[key]) for key in PREPROCESSING_KEYS}


def stamp(cfg: Cfg, manifest_sha256: str) -> dict:
    """The provenance fields every artifact stores. ``manifest_sha256`` must come from the bytes that were loaded."""
    return {"manifest_sha256": str(manifest_sha256), "preprocessing": preprocessing_of(cfg)}


def _same(a: Any, b: Any) -> bool:
    """Equality that treats lists and tuples alike and ignores the type of mapping."""
    return json.dumps(to_plain(a), sort_keys=True, default=str) == json.dumps(to_plain(b), sort_keys=True, default=str)


def differing_keys(recorded: Mapping, current: Mapping, keys: Iterable[str] | None = None) -> list[str]:
    """Keys whose values differ. A key present on one side only counts as differing."""
    names = sorted(set(recorded) | set(current)) if keys is None else list(keys)
    missing = object()
    return [k for k in names
            if recorded.get(k, missing) is missing or current.get(k, missing) is missing
            or not _same(recorded[k], current[k])]


def describe_differences(recorded: Mapping, current: Mapping, keys: Iterable[str]) -> str:
    """``key: stored=<a> current=<b>`` for every key, for an error message."""
    return "; ".join(f"{k}: stored={recorded.get(k, '<absent>')!r} current={current.get(k, '<absent>')!r}" for k in keys)


def require_same_manifest(recorded: str | None, current: str, what: str) -> None:
    """Refuse an artifact that was made under another manifest, or that does not say which."""
    if not recorded:
        raise LeakageError(
            f"{what} does not record the manifest it was made under, so it cannot be shown to respect the "
            "current participant split. Make it again with the current code.")
    if str(recorded) != str(current):
        raise LeakageError(
            f"{what} was made under a different manifest (recorded {str(recorded)[:12]}..., current "
            f"{str(current)[:12]}...). The participant split may differ, so using it could carry participants "
            "across train / validation / test. Make it again under the current manifest.")


def require_compatible(saved: Mapping, cfg: Cfg, manifest_sha256: str, what: str) -> None:
    """The check every reader runs before it uses a stored artifact: same manifest, same crop preparation."""
    require_same_manifest(saved.get("manifest_sha256"), manifest_sha256, what)
    recorded = saved.get("preprocessing")
    if recorded is None and isinstance(saved.get("data_cfg"), Mapping):
        # Denoiser checkpoints have always stored the whole data section; read the same fields from there.
        recorded = {key: saved["data_cfg"].get(key) for key in PREPROCESSING_KEYS}
    if recorded is None:
        raise IncompatibleArtifactError(f"{what} does not record how its crops were prepared. Make it again.")
    current = preprocessing_of(cfg)
    changed = differing_keys(recorded, current, PREPROCESSING_KEYS)
    if changed:
        raise IncompatibleArtifactError(
            f"{what} was made with a different crop preparation ({describe_differences(recorded, current, changed)}). "
            "Use the settings it was made with, or make it again.")
