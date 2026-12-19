#!/usr/bin/env bash
# Start a DeskPilot dashboard full of fictional demo data on http://127.0.0.1:8790
# Usage: examples/demo/run_demo.sh [--with-llm]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="$HERE/.demo"
rm -rf "$WORK" && mkdir -p "$WORK/backups"
export DESKPILOT_BACKGROUND_INDEXING=false
export DESKPILOT_BACKUP_DIR="$WORK/backups"
export DESKPILOT_OWNER_EMAILS=alex@brightline.example
cd "$HERE"
python seed.py "$WORK/demo.db"
python backdate.py "$WORK/demo.db"
if [[ "${1:-}" == "--with-llm" ]]; then python generate_ai.py "$WORK/demo.db"; fi
deskpilot backup --db "$WORK/demo.db" >/dev/null
echo "Demo dashboard: http://127.0.0.1:8790  (Ctrl+C to stop)"
exec deskpilot serve --host 127.0.0.1 --port 8790 --db "$WORK/demo.db" --ics "$HERE/today.ics" --memory "$HERE/demo-memory.md"
