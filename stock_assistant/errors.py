"""User-facing application errors."""

from __future__ import annotations


class StockAssistantError(Exception):
    """Base class for errors that should be shown to the user."""


class StockNotFoundError(StockAssistantError):
    """The code is supported but no matching A-share was found."""


class DataSourceError(StockAssistantError):
    """A remote data source failed or returned unusable data."""
