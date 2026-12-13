#!/usr/bin/env bash
# Rebuilds the redacted trajectories archive on the participant's machine.
# Usage: bash rebuild.sh REPO_ROOT IDENTITY_FILE
#   REPO_ROOT      the checkout that holds .env and .modal.toml
#   IDENTITY_FILE  a private file outside the repository with one argument per line, for example
#                  --replace=Jane Roe=[NAME]
set -euo pipefail
: "${1:?usage: rebuild.sh REPO_ROOT IDENTITY_FILE}" "${2:?usage: rebuild.sh REPO_ROOT IDENTITY_FILE}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IDENTITY=()
while IFS= read -r line; do [ -n "$line" ] && IDENTITY+=("$line"); done < "$2"
uv run -q --no-project --python 3.12 --with pyahocorasick python "$HERE/build_trajectories.py" \
    --selection "$HERE/trajectory_selection.json" --output-dir "$HERE/out" \
    --secret-source "$1/.env" --secret-source "$1/.modal.toml" --secret-source "$HOME/.modal.toml" \
    --secret-source "$HOME/.cache/huggingface/token" \
    --private-document "$HOME/.claude/CLAUDE.md" --private-document "$HOME/.claude/profile/profile.md" \
    --private-document "$HOME/.codex/AGENTS.md" "${IDENTITY[@]}"
