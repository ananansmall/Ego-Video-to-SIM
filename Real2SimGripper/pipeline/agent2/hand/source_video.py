"""Verify the source video associated with EgoFound3R output."""
import hashlib
from pathlib import Path


def verify_source_video(video, payload):
    digest = hashlib.sha256()
    with video.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    sha256 = digest.hexdigest()
    expected = payload.get("video_sha256")
    if expected is not None:
        if sha256 != expected:
            raise ValueError("EgoFound3R video SHA-256 differs from the requested source video")
    elif Path(payload["video_path"]).resolve() != video.resolve():
        raise ValueError("EgoFound3R source path differs from the requested original video")
    return sha256
