"""Allows ``python -m hoagen <command> ...``."""

import sys

from .cli import main

sys.exit(main())
