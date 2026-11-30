#!/bin/zsh
# Quick checks without the 3D simulator: following a person (FollowBench), many runs, faster than real time.
# Usage: tools/run-bench.sh [runs per scenario] [seconds per run]
cd "$(dirname "$0")/.." || exit 1
JDK="${JAVA_HOME:-/Users/meetaverma/Library/Java/JavaVirtualMachines/temurin-17.jdk/Contents/Home}"
TEAMCODE="$HOME/AndroidStudioProjects/WallE-Robot/TeamCode/src/main/java/org/firstinspires/ftc/teamcode"
CP="lib/opencv-4.9.0-0.jar:lib/RobotCore-11.1.0.jar:lib/Vision-11.1.0.jar:lib/Hardware-11.1.0.jar:lib/android-stubs.jar"
OUT=$(mktemp -d)
mkdir -p "$OUT/src"; cp "${FOLLOW:-$TEAMCODE/FollowObject.java}" "$OUT/src/FollowObject.java"   # (FOLLOW=another copy to compare)
"$JDK/bin/javac" -nowarn -XDignore.symbol.file -cp "$CP" -d "$OUT" "$TEAMCODE/PersonTracker.java" "$OUT/src/FollowObject.java" \
    "$TEAMCODE/WallEDrive.java" "$TEAMCODE/HuskyFollow.java" server/SimDrive.java tools/FollowBench.java 2>&1 | grep -E "error|Error" -A2
"$JDK/bin/java" ${=BENCH_FLAGS} -cp "$OUT:$CP" org.firstinspires.ftc.teamcode.FollowBench "${1:-10}" "${2:-30}"
rm -rf "$OUT"
