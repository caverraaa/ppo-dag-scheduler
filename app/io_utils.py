"""Shared pure-data primitives for the dashboard (no Streamlit, no core imports).

Kept in their own module so the run-manager and analytics helpers can reuse them
without importing the Streamlit presentation module (which would be circular).
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def find_column(
    columns: Iterable[object], keywords: Iterable[str], fallback: str | None = None
) -> str | None:
    """Return the first column whose (lowercased) name contains a keyword.

    Keywords are tried in order, so callers list their preferred match first.
    Falls back to ``fallback`` when nothing matches — this is what keeps the
    Results tab from crashing when a CSV schema drifts.
    """
    lowered = [(col, str(col).lower()) for col in columns]
    for keyword in keywords:
        kw = keyword.lower()
        for original, low in lowered:
            if kw in low:
                return original
    return fallback


def load_csv(path: str) -> pd.DataFrame:
    """Read a CSV defensively: a missing or malformed file yields an empty frame."""
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return pd.DataFrame()
