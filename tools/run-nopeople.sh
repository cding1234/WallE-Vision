#!/bin/zsh
# Footage with nobody in it (testdata/nopeople): does the person tracker show a "person" anyway (a wall, a chair...)?
cd "$(dirname "$0")/.." || exit 1
JDK="${JAVA_HOME:-/Users/meetaverma/Library/Java/JavaVirtualMachines/temurin-17.jdk/Contents/Home}"
TEAMCODE="$HOME/AndroidStudioProjects/WallE-Robot/TeamCode/src/main/java/org/firstinspires/ftc/teamcode"
CP="lib/opencv-4.9.0-0.jar:lib/RobotCore-11.1.0.jar:lib/Vision-11.1.0.jar:lib/android-stubs.jar"
MODEL="$HOME/AndroidStudioProjects/WallE-Robot/TeamCode/src/main/assets/object_detection_nanodet_2022nov.onnx"
OUT=$(mktemp -d); mkdir -p "$OUT/src"; cp "${TRACKER:-$TEAMCODE/PersonTracker.java}" "$OUT/src/PersonTracker.java"
"$JDK/bin/javac" -nowarn -cp "$CP" -d "$OUT" "$OUT/src/PersonTracker.java" tools/NoPeopleEval.java 2>&1 | grep -E "error" -A2
"$JDK/bin/java" -Dwalle.sim.hubSlowdown=4 -cp "$OUT:$CP" NoPeopleEval testdata/nopeople "$MODEL" 2>/dev/null | grep -v -i warn
rm -rf "$OUT"
