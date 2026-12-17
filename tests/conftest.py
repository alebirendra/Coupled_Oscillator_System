"""Shared pytest configuration."""

from __future__ import annotations

import os

# Use a non-interactive backend before any test imports pyplot.
os.environ.setdefault("MPLBACKEND", "Agg")
