"""
Turn uploaded files into page images.

Accepts PNG/JPEG (one page each) and PDF (one image per page, rendered at
a resolution suitable for handwriting recognition).
"""

from __future__ import annotations

import io
from typing import BinaryIO, Union

from PIL import Image

PDF_DPI = 200
MAX_PDF_PAGES = 30


def _read_bytes(source: Union[str, bytes, BinaryIO]) -> bytes:
    if isinstance(source, bytes):
        return source
    if isinstance(source, str):
        with open(source, "rb") as f:
            return f.read()
    data = source.read()
    if hasattr(source, "seek"):
        source.seek(0)
    return data


def is_pdf(data: bytes) -> bool:
    return data[:5] == b"%PDF-"


def pdf_to_images(data: bytes, dpi: int = PDF_DPI, max_pages: int = MAX_PDF_PAGES) -> list[Image.Image]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(data)
    try:
        pages = []
        for index in range(min(len(pdf), max_pages)):
            page = pdf[index]
            bitmap = page.render(scale=dpi / 72)
            pages.append(bitmap.to_pil().convert("RGB"))
            page.close()
        return pages
    finally:
        pdf.close()


def load_pages(source: Union[str, bytes, BinaryIO]) -> list[Image.Image]:
    """Return every page in the file as an RGB, orientation-corrected image."""

    from app.preprocessing import load_image

    data = _read_bytes(source)
    if is_pdf(data):
        return pdf_to_images(data)
    return [load_image(io.BytesIO(data))]
