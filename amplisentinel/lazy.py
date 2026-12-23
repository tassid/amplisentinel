"""A module of this package that is imported on first use."""

from __future__ import annotations

import importlib
from typing import Any


class LazyModule:
    """Stands in for ``amplisentinel.<name>``; the first attribute access imports it."""

    def __init__(self, name: str) -> None:
        object.__setattr__(self, "_lazy_name", f"{__package__}.{name}")

    def _load(self) -> Any:
        # import_module is guarded by Python's import lock, so threads may race here.
        return importlib.import_module(object.__getattribute__(self, "_lazy_name"))

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._load(), attr)

    def __setattr__(self, attr: str, value: Any) -> None:
        setattr(self._load(), attr, value)

    def __delattr__(self, attr: str) -> None:
        delattr(self._load(), attr)

    def __repr__(self) -> str:
        return f"<lazy module {object.__getattribute__(self, '_lazy_name')!r}>"
