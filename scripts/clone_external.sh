#!/usr/bin/env bash
# Clones the repositories the project builds on into external/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p external
if [ ! -d external/CaloGraph ]; then
  git clone https://github.com/dkobylianskii/CaloGraph.git external/CaloGraph
  git -C external/CaloGraph checkout -q a976b69511a0f4b5d5550bd343e2ef1b50d0d449
fi
# The sparse checkout takes the evaluation code without the rest of the website.
if [ ! -d external/CaloChallenge ]; then
  git clone --filter=blob:none --sparse https://github.com/CaloChallenge/homepage.git external/CaloChallenge
  git -C external/CaloChallenge sparse-checkout set code
  git -C external/CaloChallenge checkout -q 3073d13897f7ccc7a30ff7b419a27a9020626d56
fi
