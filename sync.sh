#!/bin/zsh
# Copies WallE's vision code from where it lives into this repository, then commits and pushes it.
# Usage: ./sync.sh "what changed"
cd "$(dirname "$0")" || exit 1
ROBOT="$HOME/AndroidStudioProjects/WallE-Robot"
TEAMCODE="$ROBOT/TeamCode/src/main/java/org/firstinspires/ftc/teamcode"
SIM="$HOME/WallESim"

mkdir -p robot/teamcode robot/assets saved-object-tracking tools
rsync -a --delete --include='PersonTracker.java' --include='FollowObject.java' --include='WallEDrive.java' --include='HuskyFollow.java' \
    --include='readme.md' --exclude='*' "$TEAMCODE/" robot/teamcode/
rsync -a --delete "$ROBOT/TeamCode/src/main/assets/" robot/assets/
rsync -a --delete "$ROBOT/saved-object-tracking/" saved-object-tracking/
rsync -a --delete --include='*.java' --include='*.sh' --exclude='*' "$SIM/tools/" tools/

git add -A
if git diff --cached --quiet; then
  echo "Nothing changed."
  exit 0
fi
git commit -q -m "${1:-Update vision code}" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01SSrAbqJrNwMCTgyk4frzTR" && echo "Committed."
if git remote get-url origin >/dev/null 2>&1; then git push -q origin HEAD && echo "Pushed."; else echo "No GitHub repository linked yet: not pushed."; fi
