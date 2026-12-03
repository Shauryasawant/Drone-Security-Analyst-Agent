"""Safe, repeatable storage paths for videos uploaded through the dashboard."""

import hashlib
from pathlib import Path


SUPPORTED_VIDEO_SUFFIXES = {".avi", ".mkv", ".mov", ".mp4", ".webm"}


def persist_uploaded_video(
    content: bytes,
    filename: str,
    upload_directory: str | Path,
) -> tuple[Path, Path, Path]:
    """Save an uploaded clip by content hash and return its paths."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_VIDEO_SUFFIXES:
        raise ValueError(f"Unsupported video format: {suffix or 'no file extension'}.")
    if not content:
        raise ValueError("The uploaded video is empty.")

    upload_id = hashlib.sha256(content).hexdigest()
    clip_directory = Path(upload_directory) / upload_id
    clip_directory.mkdir(parents=True, exist_ok=True)

    video_path = clip_directory / f"source{suffix}"
    if not video_path.exists():
        video_path.write_bytes(content)

    database_path = clip_directory / "observations.sqlite3"
    thumbnail_directory = clip_directory / "frames"
    return video_path, database_path, thumbnail_directory
