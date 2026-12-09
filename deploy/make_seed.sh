#!/bin/sh
# Cutover to GitHub Actions (2026-12-08). Stops and DISABLES the Mac launchd job (waits for a running run to
# finish), packs state/cnwriter.sqlite and logs/, encrypts them with STATE_KEY from writer/.env (AES-256,
# PBKDF2) and uploads the file to the repo's DRAFT release "state-seed" (drafts are visible only to people with
# write access). Then dispatch the workflow with mode=seed and set the variable CNW_CLOUD_LIVE=true.
# Undo (back to the Mac): launchctl enable gui/$(id -u)/com.cnwriter.writer && launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.cnwriter.writer.plist
set -eu
WRITER_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$WRITER_DIR"
REPO="${CNW_REPO:-doux124/wsdm-cn-writer}"
PLIST="$HOME/Library/LaunchAgents/com.cnwriter.writer.plist"
STATE_KEY="$(sed -n 's/^STATE_KEY=//p' .env | head -1)"
[ -n "$STATE_KEY" ] || { echo "STATE_KEY missing from .env" >&2; exit 1; }
export STATE_KEY
OUT="$(mktemp -d)/seed.tar.gz.enc"

# stop the Mac job for good (disable survives reboots), never in the middle of a run
/usr/bin/lockf -t 1800 state/run.lock /bin/sh -c '
  launchctl disable "gui/$(id -u)/com.cnwriter.writer"
  launchctl bootout "gui/$(id -u)" "$1" 2>/dev/null || true
' sh "$PLIST"
echo "Mac job stopped and disabled"

COPYFILE_DISABLE=1 tar czf - --exclude 'logs/offline' state/cnwriter.sqlite logs \
  | openssl enc -aes-256-cbc -pbkdf2 -iter 200000 -salt -pass env:STATE_KEY -out "$OUT"
ls -la "$OUT"

if gh api "repos/$REPO/releases" --jq '.[] | select(.draft and .name == "state-seed") | .id' | grep -q .; then
  id=$(gh api "repos/$REPO/releases" --jq '[.[] | select(.draft and .name == "state-seed")][0].id')
  old=$(gh api "repos/$REPO/releases/$id/assets" --jq '.[] | select(.name == "seed.tar.gz.enc") | .id')
  # a release cannot hold two assets with one name: rename the old one instead of deleting it
  [ -n "$old" ] && gh api -X PATCH "repos/$REPO/releases/assets/$old" -f name="seed_$(date +%Y%m%d_%H%M%S).tar.gz.enc" > /dev/null
  url=$(gh api "repos/$REPO/releases/$id" --jq '.upload_url' | sed 's/{.*//')
  gh api -X POST -H "Content-Type: application/octet-stream" "$url?name=seed.tar.gz.enc" --input "$OUT" > /dev/null
else
  gh release create state-seed --repo "$REPO" --draft --title state-seed \
    --notes "Encrypted writer state for the Actions cutover (AES-256, key in the STATE_KEY secret). Never published." "$OUT"
fi
echo "seed uploaded to the draft release state-seed of $REPO"
