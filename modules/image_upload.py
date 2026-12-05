"""Chest X-ray upload validation and safe storage (Module 2)."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import uuid

from PIL import Image, UnidentifiedImageError
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


class UploadValidationError(ValueError):
    """Raised when an uploaded chest X-ray fails format, size, or image checks."""


@dataclass(frozen=True)
class SavedUpload:
    original_filename: str
    relative_path: str  # Relative to static/, using forward slashes
    absolute_path: Path
    size_bytes: int


def is_allowed_extension(filename: str) -> bool:
    """Return True if filename has an allowed JPG/JPEG/PNG extension."""
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def validate_and_save_upload(
    file_storage: FileStorage | None,
    static_root: str | Path,
    user_id: int,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> SavedUpload:
    """Validate uploaded image format, size, and integrity, then store safely."""
    if file_storage is None or not file_storage.filename:
        raise UploadValidationError("Please choose a chest X-ray image file to upload.")

    safe_original = secure_filename(file_storage.filename) or "xray_upload"
    if not is_allowed_extension(safe_original):
        raise UploadValidationError(
            "Unsupported file format. Only JPG, JPEG, and PNG images are allowed."
        )

    raw_bytes = file_storage.read()
    size_bytes = len(raw_bytes)
    if size_bytes == 0:
        raise UploadValidationError("Uploaded file is empty.")
    if size_bytes > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise UploadValidationError(
            f"File exceeds the maximum allowed size of {max_mb:.0f} MB."
        )

    # Verify the bytes actually decode as a valid PNG or JPEG image.
    try:
        with Image.open(BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(BytesIO(raw_bytes)) as img:
            img_format = (img.format or "").upper()
            if img_format not in {"JPEG", "PNG"}:
                raise UploadValidationError(
                    "Invalid image content. Only valid JPEG and PNG images are accepted."
                )
    except UploadValidationError:
        raise
    except (UnidentifiedImageError, OSError) as exc:
        raise UploadValidationError("The uploaded file is not a readable image.") from exc

    ext = safe_original.rsplit(".", 1)[1].lower()
    if ext == "jpeg":
        ext = "jpg"
    unique_name = f"{uuid.uuid4().hex}.{ext}"

    rel_path = f"uploads/{int(user_id)}/{unique_name}"
    abs_path = Path(static_root) / rel_path
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    abs_path.write_bytes(raw_bytes)

    return SavedUpload(
        original_filename=safe_original,
        relative_path=rel_path,
        absolute_path=abs_path,
        size_bytes=size_bytes,
    )
