"""Safe, process-shared cache for raw VGGT-Omega predictions.

No model imports or pickle are used. Prediction trees may contain mappings, lists,
tuples, JSON scalars and NumPy/torch arrays. Files are NPZ archives with an
embedded JSON manifest and are committed by atomic rename.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import zipfile
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

_FORMAT_VERSION = 1
_MANIFEST_KEY = "__manifest__"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _json_value(value: Any, label: str) -> Any:
    """Validate and copy JSON-compatible identity data."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        out = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{label} mapping keys must be strings")
            out[key] = _json_value(item, f"{label}.{key}")
        return out
    if isinstance(value, (list, tuple)):
        return [_json_value(item, label) for item in value]
    raise TypeError(f"{label} must contain only JSON values; got {type(value).__name__}")


def _hash_file(path: Path, digest: Any) -> int:
    size = 0
    with path.open("rb") as stream:
        while True:
            block = stream.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
            size += len(block)
    return size


def _fingerprint_path(path_value: os.PathLike[str] | str) -> dict[str, Any]:
    path = Path(path_value).expanduser()
    if not path.exists():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    if path.is_file():
        digest.update(b"file\\0")
        size = _hash_file(path, digest)
        kind = "file"
    elif path.is_dir():
        digest.update(b"directory\\0")
        size = 0
        for current, dirnames, filenames in os.walk(path, followlinks=False):
            dirnames.sort()
            filenames.sort()
            current_path = Path(current)
            for filename in filenames:
                item = current_path / filename
                if not item.is_file():
                    continue
                relative = item.relative_to(path).as_posix().encode("utf-8")
                digest.update(len(relative).to_bytes(8, "big"))
                digest.update(relative)
                item_size = _hash_file(item, digest)
                digest.update(item_size.to_bytes(8, "big"))
                size += item_size
        kind = "directory"
    else:
        raise ValueError(f"Fingerprint path is neither a regular file nor directory: {path}")
    return {"kind": kind, "sha256": digest.hexdigest(), "size_bytes": size}


def weight_identity(weights_path, cache_dir):
    """Reuse a local digest only for the same unchanged regular file."""
    path = Path(weights_path).resolve(strict=True)
    if cache_dir is None or not path.is_file():
        return _fingerprint_path(path)
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "weights.digest.json"

    def stamp():
        st = path.stat()
        return [str(path), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]

    original = stamp()
    try:
        entry = json.loads(dest.read_text())
        digest = entry["sha256"]
        if (entry["stamp"] == original and isinstance(digest, str) and len(digest) == 64
                and len(bytes.fromhex(digest)) == 32):
            return {"kind": "file", "sha256": digest, "size_bytes": original[3]}
    except (OSError, ValueError, TypeError, KeyError):
        pass
    verified = _fingerprint_path(path)
    if stamp() != original:
        raise RuntimeError("Weight file changed during hashing")
    with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as tmp:
        json.dump({"stamp": original, "sha256": verified["sha256"]}, tmp)
    os.replace(tmp.name, dest)
    return verified


def build_identity(
    video_path: os.PathLike[str] | str,
    *,
    model_version: str,
    digest_dir=None,
    weights_path: os.PathLike[str] | str | None = None,
    sampling: Mapping[str, Any],
    resolution: Mapping[str, Any],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Hash inputs and include model release, sampling, and resolution settings."""
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("model_version must be a non-empty version identifier")
    if not isinstance(sampling, Mapping) or not isinstance(resolution, Mapping):
        raise TypeError("sampling and resolution must be mappings")
    return {
        "schema": _FORMAT_VERSION,
        "model": "vggt_omega",
        "model_version": model_version.strip(),
        "video": _fingerprint_path(video_path),
        "weights": weight_identity(weights_path, digest_dir) if weights_path is not None else None,
        "sampling": _json_value(sampling, "sampling"),
        "resolution": _json_value(resolution, "resolution"),
        "extra": _json_value(extra or {}, "extra"),
    }


def _validate_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(identity, Mapping):
        raise TypeError("identity must be a mapping returned by build_identity")
    normalized = _json_value(identity, "identity")
    required = {"schema", "model", "model_version", "video", "weights", "sampling", "resolution", "extra"}
    if set(normalized) != required or normalized.get("schema") != _FORMAT_VERSION:
        raise ValueError("identity is incomplete or uses an unsupported schema")
    if normalized.get("model") != "vggt_omega" or not normalized.get("model_version"):
        raise ValueError("identity must name a VGGT-Omega model version")
    if not isinstance(normalized["video"], dict) or not normalized["video"].get("sha256"):
        raise ValueError("identity must include a video content fingerprint")
    if not isinstance(normalized["sampling"], dict) or not isinstance(normalized["resolution"], dict):
        raise ValueError("identity must include sampling and resolution mappings")
    return normalized


def _to_array(value: Any) -> np.ndarray | None:
    if isinstance(value, np.ndarray):
        array = value
    elif hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        array = value.detach().cpu().numpy()
    else:
        return None
    array = np.asarray(array)
    if array.dtype.hasobject:
        raise TypeError("object-dtype arrays are forbidden in the VGGT-Omega cache")
    return array


def _encode_tree(value: Any, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    array = _to_array(value)
    if array is not None:
        name = f"arr_{len(arrays):06d}"
        arrays[name] = array
        return {"kind": "array", "name": name}
    if isinstance(value, Mapping):
        entries = []
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError("prediction mapping keys must be strings")
            entries.append([key, _encode_tree(child, arrays)])
        return {"kind": "mapping", "items": entries}
    if isinstance(value, list):
        return {"kind": "list", "items": [_encode_tree(child, arrays) for child in value]}
    if isinstance(value, tuple):
        return {"kind": "tuple", "items": [_encode_tree(child, arrays) for child in value]}
    if isinstance(value, np.generic):
        return _encode_tree(value.item(), arrays)
    if value is None or isinstance(value, (str, bool, int)):
        return {"kind": "scalar", "value": value}
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("prediction scalars must be finite")
        return {"kind": "scalar", "value": value}
    raise TypeError(f"unsupported prediction value: {type(value).__name__}")


def _decode_tree(node: Any, archive: Any) -> Any:
    if not isinstance(node, dict) or not isinstance(node.get("kind"), str):
        raise ValueError("invalid cache prediction tree")
    kind = node["kind"]
    if kind == "array":
        name = node.get("name")
        if not isinstance(name, str) or name == _MANIFEST_KEY or name not in archive.files:
            raise ValueError("invalid cache array reference")
        array = np.array(archive[name], copy=True)
        if array.dtype.hasobject:
            raise ValueError("object arrays are forbidden")
        return array
    if kind == "mapping":
        items = node.get("items")
        if not isinstance(items, list):
            raise ValueError("invalid cache mapping")
        result = {}
        for entry in items:
            if not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[0], str):
                raise ValueError("invalid cache mapping entry")
            if entry[0] in result:
                raise ValueError("duplicate cache mapping key")
            result[entry[0]] = _decode_tree(entry[1], archive)
        return result
    if kind in ("list", "tuple"):
        items = node.get("items")
        if not isinstance(items, list):
            raise ValueError("invalid cache sequence")
        result = [_decode_tree(item, archive) for item in items]
        return tuple(result) if kind == "tuple" else result
    if kind == "scalar":
        value = node.get("value")
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float) and math.isfinite(value):
            return value
    raise ValueError("invalid cache tree node")


class VGGTOmegaPredictionCache:
    """Atomic NPZ cache with inter-process single-flight computation."""

    def __init__(self, cache_dir: os.PathLike[str] | str):
        self.cache_dir = Path(cache_dir).expanduser()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, identity: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        normalized = _validate_identity(identity)
        key = hashlib.sha256(_canonical_json(normalized).encode("utf-8")).hexdigest()
        return key, normalized

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.npz"

    @contextmanager
    def _lock(self, key: str):
        lock_path = self.cache_dir / f"{key}.lock"
        with lock_path.open("a+b") as lock_file:
            try:
                import fcntl
            except ImportError:  # pragma: no cover - Windows support
                import msvcrt
                lock_file.seek(0)
                if lock_file.read(1) == b"":
                    lock_file.write(b"0")
                    lock_file.flush()
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def load(self, identity: Mapping[str, Any]) -> dict[str, Any] | None:
        key, normalized = self._key(identity)
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as archive:
                if _MANIFEST_KEY not in archive.files:
                    return None
                raw = archive[_MANIFEST_KEY]
                if raw.shape != () or raw.dtype.kind not in "US":
                    return None
                manifest = json.loads(str(raw.item()))
                if manifest.get("format") != _FORMAT_VERSION or manifest.get("identity") != normalized:
                    return None
                predictions = _decode_tree(manifest.get("tree"), archive)
                return predictions if isinstance(predictions, dict) else None
        except (OSError, ValueError, KeyError, TypeError, EOFError, json.JSONDecodeError, zipfile.BadZipFile):
            return None

    def _store_unlocked(self, identity: Mapping[str, Any], predictions: Mapping[str, Any]) -> Path:
        key, normalized = self._key(identity)
        if not isinstance(predictions, Mapping):
            raise TypeError("predictions must be a mapping")
        arrays: dict[str, np.ndarray] = {}
        tree = _encode_tree(predictions, arrays)
        manifest = {"format": _FORMAT_VERSION, "identity": normalized, "tree": tree}
        arrays[_MANIFEST_KEY] = np.asarray(_canonical_json(manifest), dtype=np.str_)
        target = self._path(key)
        fd, temp_name = tempfile.mkstemp(prefix=f".{key}.", suffix=".tmp", dir=self.cache_dir)
        try:
            with os.fdopen(fd, "wb") as stream:
                np.savez(stream, **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, target)
            try:
                dir_fd = os.open(self.cache_dir, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass
        finally:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass
        return target

    def store(self, identity: Mapping[str, Any], predictions: Mapping[str, Any]) -> Path:
        key, _ = self._key(identity)
        with self._lock(key):
            return self._store_unlocked(identity, predictions)

    def get_or_compute(
        self,
        identity: Mapping[str, Any],
        compute: Callable[[], Mapping[str, Any]],
    ) -> tuple[dict[str, Any], bool]:
        """Return predictions and cache_hit; only one process computes a key."""
        if not callable(compute):
            raise TypeError("compute must be callable")
        key, _ = self._key(identity)
        with self._lock(key):
            cached = self.load(identity)
            if cached is not None:
                return cached, True
            predictions = compute()
            if not isinstance(predictions, Mapping):
                raise TypeError("compute() must return a prediction mapping")
            self._store_unlocked(identity, predictions)
            stored = self.load(identity)
            if stored is None:
                raise IOError("VGGT-Omega cache entry could not be read after atomic commit")
            return stored, False
