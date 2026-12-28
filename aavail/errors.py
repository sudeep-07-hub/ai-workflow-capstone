"""Exception hierarchy for the AAVAIL package."""

from __future__ import annotations


class AAVAILError(Exception):
    """Base class for every package-specific error."""


class DataSourceError(AAVAILError):
    """Invoice data is missing, unreadable or does not match the schema."""


class UnknownSeriesError(AAVAILError):
    """A series (country slug or ``all``) has no data/model behind it."""

    def __init__(self, series: str, available: list[str] | None = None) -> None:
        self.series = series
        self.available = sorted(available or [])
        message = f"unknown series '{series}'"
        if self.available:
            message += f"; available series: {', '.join(self.available)}"
        super().__init__(message)


class FeatureRangeError(AAVAILError):
    """A target date cannot be turned into a feature row from the history."""


class ModelNotFoundError(AAVAILError):
    """No trained model artifact exists for the requested series."""
