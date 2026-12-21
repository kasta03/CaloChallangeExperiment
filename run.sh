#!/usr/bin/env bash
# The whole pipeline, about 3 hours on an RTX 5080.
set -euo pipefail
cd "$(dirname "$0")"
uv run pytest -q
uv run python diffusion.py official
uv run python diffusion.py mpnn
uv run python diffusion.py gat
uv run python gan.py
uv run python evaluate.py
uv run python speed.py
uv run python plots.py
uv run python tables.py
