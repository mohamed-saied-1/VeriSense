from __future__ import annotations

from fastapi import HTTPException, UploadFile

from ..core.config import get_settings


async def read_upload(file: UploadFile) -> bytes:
    limit = get_settings().max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File exceeds the {get_settings().max_upload_mb} MB upload limit.")
    if not data:
        raise HTTPException(422, "Empty file.")
    return data
