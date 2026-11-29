#!/bin/zsh
# Quick checks of the person tracker on recorded footage (testdata/), without the 3D simulator. The detector runs
# 4 times slower, like on the Control Hub. Prints how often it kept the right person, and how far off the distance was.
# Usage: tools/run-vision.sh [runs]   (VISION_FLAGS="-Drough=1": with webcam-like light changes and noise)
cd "$(dirname "$0")/.." || exit 1
JDK="${JAVA_HOME:-/Users/meetaverma/Library/Java/JavaVirtualMachines/temurin-17.jdk/Contents/Home}"
TEAMCODE="$HOME/AndroidStudioProjects/WallE-Robot/TeamCode/src/main/java/org/firstinspires/ftc/teamcode"
CP="lib/opencv-4.9.0-0.jar:lib/RobotCore-11.1.0.jar:lib/Vision-11.1.0.jar:lib/android-stubs.jar"
MODEL="$HOME/AndroidStudioProjects/WallE-Robot/TeamCode/src/main/assets/object_detection_nanodet_2022nov.onnx"
OUT=$(mktemp -d)
SRC="${TRACKER:-$TEAMCODE/PersonTracker.java}"   # (TRACKER=another copy of PersonTracker.java to compare)
mkdir -p "$OUT/src" && cp "$SRC" "$OUT/src/PersonTracker.java"
"$JDK/bin/javac" -nowarn -cp "$CP" -d "$OUT" "$OUT/src/PersonTracker.java" tools/PersonEval.java 2>&1 | grep -E "error" -A2
for r in $(seq 1 ${1:-1}); do
  echo "Someone walks past, WallE turns, they walk away fast (testdata/hard):"
  "$JDK/bin/java" -Dwalle.sim.hubSlowdown=4 ${=VISION_FLAGS} -cp "$OUT:$CP" PersonEval testdata/hard "$MODEL" 2>/dev/null | grep -v -i warn
  echo "Walks away and back, sideways, turns round, walks off half-turned (testdata/walk3):"
  "$JDK/bin/java" -Dwalle.sim.hubSlowdown=4 ${=VISION_FLAGS} -Dbounds=0,260,410,550 -cp "$OUT:$CP" PersonEval testdata/walk3 "$MODEL" 2>/dev/null | grep -v -i warn
done
rm -rf "$OUT"
