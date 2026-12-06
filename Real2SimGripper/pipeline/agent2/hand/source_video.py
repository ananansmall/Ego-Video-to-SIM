"""Verify the source video associated with EgoFound3R output."""
import hashlib
import json
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_source_video(video, payload, ef_path=None, require_digest=False):
    sha256 = sha256_file(video)
    expected = payload.get("video_sha256")
    if expected is not None:
        if sha256 != expected:
            raise ValueError("EgoFound3R video SHA-256 differs from the requested source video")
    elif ef_path is not None and (ef_path.parent.parent / ".pipeline/ef3r.identity.json").is_file():
        receipt = json.loads((ef_path.parent.parent / ".pipeline/ef3r.identity.json").read_text())
        if (receipt.get("stage") != "ef3r"
                or receipt["inputs"]["video"].get("sha256") != sha256
                or receipt["outputs"][ef_path.name].get("sha256") != sha256_file(ef_path)):
            raise ValueError("EgoFound3R source video or output SHA-256 differs from the producer receipt")
    elif require_digest:
        raise ValueError("EgoFound3R cache lacks both an embedded source SHA and a verified producer receipt")
    elif Path(payload["video_path"]).resolve() != video.resolve():
        raise ValueError("EgoFound3R source path differs from the requested original video")
    return sha256
