# -*- coding: utf-8 -*-
"""Compiler backends for nn-architect-cli.

Each submodule exposes a ``compile_<target>`` function. Backends that need
extra dependencies raise :class:`RuntimeError` with a pip install hint when
those dependencies are not importable.
"""

from __future__ import annotations

__all__: list[str] = []
