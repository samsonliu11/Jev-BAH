#!/usr/bin/env python3
import sys

if sys.version_info < (3, 10):
    sys.stderr.write("Jev-BAH requires Python 3.10, 3.11 or 3.12 (found %d.%d).\n" % sys.version_info[:2])
    sys.exit(2)
if sys.version_info >= (3, 13):
    sys.stderr.write("Note: Python %d.%d is unsupported; use 3.10-3.12.\n" % sys.version_info[:2])

from jevbah_public.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
