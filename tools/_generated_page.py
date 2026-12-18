"""Write or check a generated documentation page, for the ``generate_*_docs.py`` tools."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def run(
    argv: list[str] | None,
    *,
    description: str | None,
    generate: Callable[[], str],
    output_path: Path,
    source: str,
    script: str,
) -> int:
    """Write ``generate()`` to ``output_path``, or with ``--check`` exit 1 if the committed page differs."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if the committed page differs from the generated content.",
    )
    args = parser.parse_args(argv)

    content = generate()
    page = output_path.relative_to(REPO_ROOT)
    if args.check:
        committed = output_path.read_text(encoding="utf-8") if output_path.exists() else ""
        if committed != content:
            print(f"{page} is out of date with the {source}. Run: uv run python {script}", file=sys.stderr)
            return 1
        print(f"{page} is up to date.")
        return 0

    output_path.write_text(content, encoding="utf-8")
    print(f"Wrote {page}")
    return 0
