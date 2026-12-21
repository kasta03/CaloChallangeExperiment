#!/usr/bin/env bash
# The whole pipeline, about 3 hours on an RTX 5080.
set -euo pipefail
cd "$(dirname "$0")"
uv run pytest -q
uv run python -W ignore diffusion.py official
uv run python -W ignore diffusion.py mpnn
uv run python -W ignore diffusion.py gat
uv run python -W ignore gan.py
uv run python evaluate.py
uv run python -W ignore speed.py
uv run python plots.py
