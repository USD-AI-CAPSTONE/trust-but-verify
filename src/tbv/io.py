"""Small I/O helpers shared across the package."""

import json


def read_jsonl(path):
    """Read a JSON-lines file into a list of dicts, skipping blank lines."""
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
