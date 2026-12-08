#!/bin/sh
# Switch the live launchd job to another LLM chain, e.g. on 11 Dec SGT:  deploy/switch_profile.sh free_bonus
# (2026-12-08) Bonus registration "<50B total" means no Grok from 12 Dec, so the live job must run free_bonus.
# Shadow mode switches itself off when the live profile equals shadow.chain (cli.py), so config.yaml needs no edit.
# Waits for any running run to finish (holds the run lock), keeps a copy of the old plist in ~/Downloads/discard,
# edits the profile in the installed plist and the template, and reloads the job. Nothing is deleted.
set -eu
NEW="${1:?usage: deploy/switch_profile.sh <profile>}"
WRITER_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PY="$WRITER_DIR/../.venv/bin/python"
PLIST="${CNW_PLIST:-$HOME/Library/LaunchAgents/com.cnwriter.writer.plist}"        # overridable for a dry test
TEMPLATE="${CNW_TEMPLATE:-$WRITER_DIR/deploy/com.cnwriter.writer.plist.template}"
RELOAD="${CNW_RELOAD:-1}"                                                       # 0: edit files only
LOCK="$WRITER_DIR/state/run.lock"

# the profile must exist in config.yaml (as a chain or a single profile)
(cd "$WRITER_DIR" && "$PY" -c "
import sys; from cnwriter.config import load_config
c = load_config(None); n = sys.argv[1]
sys.exit(0 if n in (c.get('chains') or {}) or n in (c.get('profiles') or {}) else 'unknown profile: ' + n)" "$NEW")

OLD="$(sed -n 's#.*<string>--profile</string><string>\([^<]*\)</string>.*#\1#p' "$PLIST" | head -1)"
[ -n "$OLD" ] || { echo "no --profile in $PLIST" >&2; exit 1; }
[ "$OLD" != "$NEW" ] || { echo "already on $NEW"; exit 0; }

mkdir -p "$HOME/Downloads/discard"
cp -p "$PLIST" "$HOME/Downloads/discard/com.cnwriter.writer_before_${NEW}_$(date +%Y-%m-%d_%H%M%S).plist"

# hold the run lock (up to 30 min) so the job is never reloaded in the middle of a run
/usr/bin/lockf -t 1800 "$LOCK" /bin/sh -c '
  set -eu
  for f in "$1" "$2"; do
    sed -i "" "s#<string>--profile</string><string>$3</string>#<string>--profile</string><string>$4</string>#" "$f"
  done
  if [ "$5" = 1 ]; then
    launchctl bootout "gui/$(id -u)" "$1" 2>/dev/null || true
    launchctl bootstrap "gui/$(id -u)" "$1"
  fi
' sh "$PLIST" "$TEMPLATE" "$OLD" "$NEW" "$RELOAD"

echo "switched live job: $OLD -> $NEW"
grep -- "--profile" "$PLIST"
if [ "$RELOAD" = 1 ]; then launchctl print "gui/$(id -u)/com.cnwriter.writer" | grep -E "^\s+state =" | head -1; fi
