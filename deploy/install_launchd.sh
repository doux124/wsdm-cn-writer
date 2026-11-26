#!/bin/sh
# Installs the hourly launchd job for the writer. Run only after the user approves live running.
# Keys are read from writer/.env by the program itself (python-dotenv), not from the plist.
set -eu
WRITER_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-$WRITER_DIR/../.venv/bin/python}"
DEST="$HOME/Library/LaunchAgents/com.cnwriter.writer.plist"
mkdir -p "$WRITER_DIR/logs" "$HOME/Library/LaunchAgents"
if [ -e "$DEST" ]; then
  mkdir -p "$HOME/Downloads/discard"
  mv "$DEST" "$HOME/Downloads/discard/com.cnwriter.writer_$(date +%Y-%m-%d_%H%M%S).plist"
fi
sed -e "s#__WRITER_DIR__#$WRITER_DIR#g" -e "s#__PYTHON__#$PYTHON#g" \
  "$WRITER_DIR/deploy/com.cnwriter.writer.plist.template" > "$DEST"
launchctl unload "$DEST" 2>/dev/null || true
launchctl load "$DEST"
echo "installed $DEST (runs hourly). Stop with: launchctl unload $DEST"
