#!/bin/zsh
# The person walks out of the picture to the left and right (testdata/exits): does the tracker say the right side?
cd "$(dirname "$0")/.." || exit 1
JDK="${JAVA_HOME:-/Users/meetaverma/Library/Java/JavaVirtualMachines/temurin-17.jdk/Contents/Home}"
TEAMCODE="$HOME/AndroidStudioProjects/WallE-Robot/TeamCode/src/main/java/org/firstinspires/ftc/teamcode"
CP="lib/opencv-4.9.0-0.jar:lib/RobotCore-11.1.0.jar:lib/Vision-11.1.0.jar:lib/android-stubs.jar"
MODEL="$HOME/AndroidStudioProjects/WallE-Robot/TeamCode/src/main/assets/object_detection_nanodet_2022nov.onnx"
OUT=$(mktemp -d); mkdir -p "$OUT/src"; cp "${TRACKER:-$TEAMCODE/PersonTracker.java}" "$OUT/src/PersonTracker.java"
"$JDK/bin/javac" -nowarn -cp "$CP" -d "$OUT" "$OUT/src/PersonTracker.java" tools/ExitEval.java 2>&1 | grep -E "error" -A2
for r in $(seq 1 ${1:-1}); do "$JDK/bin/java" -Dwalle.sim.hubSlowdown=4 -cp "$OUT:$CP" ExitEval testdata/exits "$MODEL" 2>/dev/null | grep -v -i warn; done
rm -rf "$OUT"
