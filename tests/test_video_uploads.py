"""Tests for repeatable and isolated storage of dashboard video uploads."""

from pathlib import Path

import pytest

from src.video_uploads import persist_uploaded_video


def test_upload_paths_are_stable_and_separate_for_each_clip(tmp_path: Path) -> None:
    upload_root = tmp_path / "uploads"
    first = persist_uploaded_video(b"clip one", "patrol.MP4", upload_root)
    same_clip = persist_uploaded_video(b"clip one", "patrol.MP4", upload_root)
    second = persist_uploaded_video(b"clip two", "patrol.mp4", upload_root)

    assert first == same_clip
    assert first[0].read_bytes() == b"clip one"
    assert first[1] != second[1]
    assert first[2].name == "frames"


@pytest.mark.parametrize(
    ("content", "filename"),
    [(b"clip", "image.png"), (b"", "empty.mp4")],
)
def test_upload_rejects_empty_or_unsupported_files(
    tmp_path: Path,
    content: bytes,
    filename: str,
) -> None:
    with pytest.raises(ValueError):
        persist_uploaded_video(content, filename, tmp_path / "uploads")
