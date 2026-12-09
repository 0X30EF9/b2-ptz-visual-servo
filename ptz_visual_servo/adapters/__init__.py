"""Pluggable hardware and middleware adapters (all optional dependencies lazy-loaded)."""

from .factory import AdapterBundle, build_adapters

__all__ = ["AdapterBundle", "build_adapters"]
