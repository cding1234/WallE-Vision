#!/bin/zsh
# Losing them with someone else in view: paints over the person we follow in testdata/hard for a while (as if they went
# behind something), while the passer-by is still there. Prints how often WallE locked on to someone else meanwhile
# (should be 0), and how soon it found them again once they were back.
# Usage: tools/run-relock.sh [runs]   (TRACKER=another copy of PersonTracker.java to compare; RELOCK_FLAGS="-Dwalle.relockLooks=3" to try settings)
cd "$(dirname "$0")/.." || exit 1
JDK="${JAVA_HOME:-/Users/meetaverma/Library/Java/JavaVirtualMachines/temurin-17.jdk/Contents/Home}"
TEAMCODE="$HOME/AndroidStudioProjects/WallE-Robot/TeamCode/src/main/java/org/firstinspires/ftc/teamcode"
CP="lib/opencv-4.9.0-0.jar:lib/RobotCore-11.1.0.jar:lib/Vision-11.1.0.jar:lib/android-stubs.jar"
MODEL="$HOME/AndroidStudioProjects/WallE-Robot/TeamCode/src/main/assets/object_detection_nanodet_2022nov.onnx"
OUT=$(mktemp -d)
mkdir -p "$OUT/src" && cp "${TRACKER:-$TEAMCODE/PersonTracker.java}" "$OUT/src/PersonTracker.java"
"$JDK/bin/javac" -nowarn -cp "$CP" -d "$OUT" "$OUT/src/PersonTracker.java" tools/PersonEval.java 2>&1 | grep -E "error" -A2
for w in ${=RELOCK_WINDOWS:-400-470 380-490 300-360}; do   # (the first two: while the passer-by is in view; the last: on their own)
  for r in $(seq 1 ${1:-1}); do
    echo -n "hidden in pics $w: "
    "$JDK/bin/java" -Dwalle.sim.hubSlowdown=4 ${=RELOCK_FLAGS} -Dhide=$w -Dmem="$OUT/people$w$r.bin" -cp "$OUT:$CP" PersonEval testdata/hard "$MODEL" 2>/dev/null | grep "^hidden" | sed 's/^hidden [0-9]* pics: //'
  done
done
rm -rf "$OUT"
