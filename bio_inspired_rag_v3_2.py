#!/usr/bin/env python3
"""Backwards-compatible entrypoint re-exporting the 5-stage BioRAG package."""

from BioRAG import *  # noqa: F401, F403
from BioRAG import _PAREN_DISAMBIG_RE, _xla_mark_step  # noqa: F401

if __name__ == "__main__":
    main()
