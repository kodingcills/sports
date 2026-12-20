#!/bin/sh
# Render, lint and (re)load the challenger shadow LaunchAgent. Touches only com.sports.shadow.m3compa.
#   deploy/launchd/install_m3compa.sh <worktree> <main checkout data dir>
set -eu
WORKTREE=$(cd "${1:?worktree path}" && pwd)
DATA_ROOT=$(cd "${2:?data root: the main checkout data dir}" && pwd)
LABEL=com.sports.shadow.m3compa
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
DOMAIN="gui/$(id -u)"
[ -x "$WORKTREE/.venv/bin/python" ] || { echo "no venv at $WORKTREE/.venv" >&2; exit 1; }
mkdir -p "$DATA_ROOT/shadow_l2_m3_compA" "$HOME/Library/LaunchAgents"
sed -e "s|__WORKTREE__|$WORKTREE|g" -e "s|__DATA_ROOT__|$DATA_ROOT|g" \
    "$(dirname "$0")/$LABEL.plist.template" > "$PLIST.tmp"
plutil -lint "$PLIST.tmp"
mv "$PLIST.tmp" "$PLIST"
launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
# bootout returns before the daemon finishes its graceful stop (ExitTimeOut 90 s); bootstrapping while the label is
# still registered fails with "Bootstrap failed: 5: Input/output error"
i=0
while launchctl list | grep -qF "$LABEL" && [ "$i" -lt 120 ]; do sleep 1; i=$((i + 1)); done
launchctl bootstrap "$DOMAIN" "$PLIST"
launchctl list | grep -F "$LABEL" || true
