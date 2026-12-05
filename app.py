#!/usr/bin/env python3
import sys

if sys.version_info < (3, 10):
    sys.stderr.write("Python 3.10, 3.11 or 3.12 is required.\n")
    sys.exit(2)

from jevbah_public.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["--gui", *sys.argv[1:]]))
