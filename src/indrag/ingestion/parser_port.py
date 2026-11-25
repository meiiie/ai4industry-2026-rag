"""Clean DocumentParserPort interface (adapted from Wiii MIT core)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from indrag.schemas import ParsedDocument


class DocumentParserPort(ABC):
    """Abstract port for offline document-to-Markdown conversion."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Identifier of the parser backend."""

    @property
    @abstractmethod
    def is_available(self) -> bool:
        """Whether underlying libraries/binaries are installed and usable."""

    @abstractmethod
    def supported_formats(self) -> set[str]:
        """Lowercase file extensions with leading dot, e.g. {'.pdf', '.png'}."""

    @abstractmethod
    async def parse(self, file_path: Path, options: dict | None = None) -> ParsedDocument:
        """Convert file_path into a structured ParsedDocument."""
