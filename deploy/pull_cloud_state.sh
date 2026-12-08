#!/bin/sh
# Download the newest encrypted state copy from the GitHub Actions writer and unpack it into
# writer/cloud/<UTC stamp>/ (state/ and logs/), plus the symlink writer/cloud/latest. Read-only for the cloud.
# Then e.g.:  CNW_LOGS=cloud/latest/logs ../.venv/bin/python mining/shadow_report.py 1
set -eu
WRITER_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$WRITER_DIR"
REPO="${CNW_REPO:-doux124/wsdm-cn-writer}"
STATE_KEY="$(sed -n 's/^STATE_KEY=//p' .env | head -1)"
[ -n "$STATE_KEY" ] || { echo "STATE_KEY missing from .env" >&2; exit 1; }
export STATE_KEY
art=$(gh api "repos/$REPO/actions/artifacts?name=cnwriter-state&per_page=1" --jq '.artifacts[0] | "\(.id) \(.created_at)"')
[ -n "$art" ] || { echo "no cnwriter-state artifact yet" >&2; exit 1; }
id=${art%% *}; created=${art#* }
DEST="cloud/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$DEST"
gh api "repos/$REPO/actions/artifacts/$id/zip" > "$DEST/artifact.zip"
unzip -q -o "$DEST/artifact.zip" -d "$DEST"
openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:STATE_KEY -in "$DEST/cnwriter-state.tar.gz.enc" | tar xzf - -C "$DEST"
ln -sfn "$(basename "$DEST")" cloud/latest
echo "artifact $id (created $created) -> $DEST"
ls "$DEST"
