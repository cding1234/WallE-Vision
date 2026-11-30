## WallE's robot code

### OpModes (pick these on the Driver Station)

| OpMode | What it does |
|---|---|
| **Follow Person** | Pick a person on the Driver Station's camera view; WallE follows them, keeping 1.6 m away. Drive by hand too. |
| **HuskyLens Follow** | Follows a person or an object with the HuskyLens instead of the webcam (basic). |
| **WallE** | Just driving: left stick = left motors, right stick = right motors, left bumper = slow. |

Following objects is switched off for now: WallE follows people only. The object tracking code
and its model are kept in `saved-object-tracking` (in the project folder, outside the app); to bring
it back, move `ObjectTracker.java` here and `object_tracking_vittrack_2023sep.onnx` (and its
licence) into `TeamCode/src/main/assets`. The two old motor tests are kept in `saved-old-tests`.

### Files

| File | What's in it |
|---|---|
| `FollowObject.java` | The Follow Person OpMode (it keeps its old file name, so the WallE Simulator finds it). All its decisions are in `FollowObject.Controller`, which the simulator runs too. Settings (stop distance, speeds) are at the top. |
| `PersonTracker.java` | Finds the people in the webcam picture and follows the one you pick, and works out how far away they are. Camera settings (where it's mounted, field of view, height) are at the top. At the bottom, `PersonTracker.PersonDetector` runs the two models. |
| `HuskyFollow.java` | The HuskyLens Follow OpMode. Its decisions are in `HuskyFollow.Controller` (the test bench runs it too: `BENCH_FLAGS="-Dhusky=true -Dfov=60" tools/run-bench.sh`). |
| `WallEDrive.java` | The four drive motors (`fl`, `bl`, `fr`, `br`), shared by both OpModes. |
| `WallE.java` | The plain driving OpMode. |

The models the camera code uses are in `TeamCode/src/main/assets`:
`object_detection_nanodet_2022nov.onnx` (NanoDet-Plus: finds people) and
`pose_estimation_mediapipe_2023mar.onnx` (MediaPipe Pose: a person's body, for their distance,
and to check a box really is a person), both from the OpenCV model zoo (Apache 2.0); and
`person_reid_osnet_ain_x0_25.onnx` (OSNet-AIN, from the Torchreid model zoo, MIT: tells people
apart by how they look, even when the light changes); and `face_detection_yunet_2023mar.onnx`
(YuNet: finds faces) and `face_recognition_sface_2021dec.onnx` (SFace: tells faces apart), the
same face models as the laptop app, from the OpenCV model zoo. Their licences are in the same folder.

### Setting up the robot (once)

On the Driver Station, Configure Robot:
- the four motors named `fl`, `bl`, `fr`, `br`
- the USB webcam named `Webcam 1` (it's in WallE's left eye)

**A different webcam.** In `PersonTracker`, set `CAMERA_FOV_DEG` to how wide it sees (side to side),
and `CAMERA_FISHEYE` to `true` if it's a fisheye lens (straight lines bend, more towards the edges:
many ultrawide webcams). The steering scales itself to the angle. Tested on recordings made to look
like a 120-degree camera: people are only 40% as big in the picture, but zoomed-in looks (below)
kept the right person 95% of the time (88% without them), and a fisheye's distances, 40% off without
`CAMERA_FISHEYE`, were 7% off with it. Faces need their eyes 10 pixels apart, so with a 120-degree
camera at 640 x 480 they're only recognised within about 1.2 m (2.9 m with a 70-degree one).

### Using Follow Person

It works like the laptop app: everyone in view gets a box, and you pick one. No calibration:
no set distance, nothing to measure first.

1. Press **INIT**. Open the camera view (Driver Station 3-dot menu > Camera Stream). Everyone
   WallE sees has a **white box**.
2. One person has a **yellow box**: whoever is nearest the middle. **LB**/**RB** (or D-pad
   left/right) move it to the next person left or right. Press **A** to follow them: their
   box turns **green** (their distance is on telemetry). (The Driver Station can't send taps on the
   camera picture to the robot code, so picking is done with buttons.)
3. Press **PLAY**. Drive with the sticks. Press **X** and WallE follows them, keeping
   `PERSON_STOP_DISTANCE_CM` (1.6 m) away. Press **X** again to drive by hand.
4. While driving: **D-pad up/down** = stop 5 cm farther/closer (1 cm with the left bumper),
   **D-pad left/right** = move the yellow box to someone else, **A** = follow them instead,
   **B** (hold) = stop, **Y** = forget them.

**How it sees people** (as the laptop app's `BodyWatcher`). The person detector (NanoDet-Plus)
looks at the newest picture over and over on its own thread, as fast as the Control Hub
allows. Each person it finds gets a box, matched to the boxes from its last look by how much
they overlap, and smoothed; a box stays for a moment after the detector stops seeing it, so it
doesn't flicker. Each new box is checked once by the pose model (MediaPipe Pose), on a second
thread (on the laptop, YOLOX does this): only boxes with a body in them count, so a wall or a
coat isn't taken for a person: a new box needs the detector to be fairly sure (40%), and the
pose model has to find a body in it twice, in two different looks. As WallE turns, every box moves with the picture.
The detector looks at a 416 x 416 picture, so the camera picture is shrunk to fit. Every other look,
once someone's picked and in view, it looks only at a square around them instead (`ZOOM_LOOKS`),
where they're up to twice as big: someone far away, or anyone with a wide-angle camera, is found
more often.

**Keeping the right person.** Between the detector's looks, points on them are followed from
picture to picture (Lucas-Kanade optical flow, OpenCV's), so their box keeps up when they walk
fast or WallE turns. How they look tells them apart from anyone else: OSNet-AIN, a tiny
person re-identification network trained on lots of real camera footage, turns each person
into 512 numbers, and the same person's numbers stay alike even when the light changes:
- someone walking past isn't mistaken for them;
- if someone steps in front of them, WallE holds where they were (and how far) and waits for
  them to come back out, rather than following the other person;
- if they're lost, they're found again anywhere in the picture as soon as the detector sees
  someone who looks like them.

Every other picture, their clothes colours (colour histograms, as in Swain and Ballard's colour
indexing, 1991) are a quick check that nobody has stepped in front of them.

**Remembering people** (as the laptop app remembers faces). Everyone WallE meets gets a number
and a label on their box: "Person 1", "Person 2", ... It keeps a few descriptions of how each
person looks (from the front, back and side, as they turn: not pictures, just numbers) in a
small file in the robot app's own storage on the Control Hub (`walle_people.bin`), so it still
knows them after it's switched off and on. The Driver Station shows how many it remembers; hold
**BACK** for 2 seconds during INIT to forget everyone.

**Faces come first.** Whenever someone's face is clearly in view (facing WallE, up to about
2.5 m away), YuNet finds it and SFace turns it into 128 numbers, and that decides who they are:
a face like a remembered one (0.40 or more) is that person, whatever they're wearing; a face like
nobody's (under 0.30) is someone new. Tested on LFW (real photos, shrunk to WallE's face sizes):
the same person scores about 0.6 and different people about 0.1, and labelling 6 people coming
and going mixed people up 0-2 times in 240 visits. Bodies (OSNet) only label someone whose face
isn't in view, and strictly (two looks in a row agreeing, clearly more like one person than the
next), because different people's bodies score close together (on Market-1501, real photos of
people, the old rule mixed people up most of the time). Someone is only remembered as new by their
body alone after 20 looks. If someone changes clothes, their face still gives the right number. When two people
cross, a box can end up on the other person: if, in the 3 seconds after crossing, the body in a
box stops matching its label (and their face hasn't just been seen), the label is dropped rather
than left on the wrong person. Labels made by older versions of the code are forgotten, as
they could have one person's look saved under another's number.

**Faces keep the right person, too.** While following someone, WallE keeps a few views of their
face. A person whose face is theirs is them, wherever they are in the picture; a person whose face
clearly isn't theirs is never taken for them, however alike their clothes. With other people about,
it checks everyone's face on every look.

**Distance** (to the front of their body: half an adult's chest depth, 12 cm, in front of their
hips; ANSUR II, the US Army's survey of 6,068 adults). From:
- **their feet**, when in view: MediaPipe Pose finds their heels and toes, and where those meet
  the floor gives their distance from the camera's height alone (`CAMERA_HEIGHT_CM`, 73). The
  most exact, so it counts for most (80%).
- **their pose**: 33 points on their body in 3D, and OpenCV's solvePnP works out how far a body
  like that must be (SQPnP, then refined with OpenCV's `solvePnPRefineLM`). It works with their
  feet or head out of view. A body bigger or smaller
  than average reads a little near or far, so while their feet are in view WallE learns how
  much, and corrects their pose by it when their feet aren't.
- very close up with neither, how much wider they've got since it was last sure.

Each new distance goes through OpenCV's Kalman filter, which keeps how far they are and how fast
that's changing, and trusts each measurement as much as it deserves (feet most, only their middle in
view least). On recordings, refining and the filter took the distance from 9.1% off on average to
8.5% (and from 10.8% to 8.6% when they're near). Also tried and left out: `solvePnPRansac` (less
accurate) and evening out the light with CLAHE before the detector looks (it found people less often).

**Driving.** WallE matches their speed. How fast they're walking = how fast WallE is going (from
its power, `WALLE_TOP_SPEED_CM_S` at full power: measure it on WallE, driving straight at full
power over 3 m) + how fast the gap is opening. WallE drives at the power for that speed straight
away, so when they speed up, slow down or stop, it does too; `KEEP_UP` learns a small correction
on top, and `BRAKE`/`BRAKE_CLOSING` slow it while the gap is closing. Once it's nearer than the
stop distance it eases off their pace (they may be stopping: the camera shows it a moment late).
Every power is also raised as the battery runs down (`NOMINAL_VOLTS`, read from the Control
Hub's voltage sensor), so a flat battery doesn't leave WallE behind. On the bench this kept the
gap about 30% closer to the stop distance while walking (flat battery: 47 cm off on average
before, 33 cm now; stopping and starting: 30 before, 22 now). Fastest: `MAX_PERSON_FOLLOW_POWER` near them, rising to
`CATCH_UP_POWER` when it has fallen more than `CATCH_UP_CM` behind. While turning toward
them, it never asks a side for more than full power: at speed that cut the turn off, and
WallE drifted until they walked out of the picture (the main way it lost people at a brisk walk).

**Turning.** Treads grip the floor until pushed hard enough, then break loose and slide, so
below a certain power WallE hardly turns at all. Steering therefore starts at the least power
that turns it: `TURN_START_POWER` standing still (about 0.4), `TURN_START_POWER_MOVING`
driving along (about 0.12). Measure both on WallE: raise the power until it just starts to
turn, and put those numbers in `FollowObject`. They don't have to be exactly in the middle:
WallE only turns once they're more than `CENTER_TOLERANCE_PIXELS` (60) off straight ahead (twice
that while it's standing still), and then turns till they're well back towards the middle, so it
doesn't keep making little turns (on the bench, 10 to 70% fewer turns). Near the edge of the picture
it turns harder (`EDGE_TURN_POWER`), so they stay in view.

**Too close.** If someone comes nearer than the stop distance, WallE backs away slowly
(`GENTLE_BACK_POWER` while only a little too close, up to `PERSON_BACK_UP_POWER` when they're
under about a metre away) until it's properly back at the stop distance. While they're near the
middle of the picture it steers by where they are smoothed over half a second, and only nudges
gently; if they're heading out of the picture it turns to keep them in view, but never with the hard
edge turn (that's only for people well away: up close a small step to the side puts them far
off-centre, and a hard turn swings right past them). At the stop distance, standing still, it turns
while creeping back a little (`CREEP_POWER`): standing treads only turn at `TURN_START_POWER` and
lurch round past them, moving treads turn gently (on the bench WallE overshot, turning back the
other way within a second, about a third less often).

**Up close.** WallE's eye is low and the webcam's view narrow, so within about a metre a person fills
most of the picture: their box's middle jumps about, and their distance is a rough guess (within
50 cm only their legs and middle are in view). So once their box is wider than half the picture
(`FILLS_VIEW`), WallE never drives towards them and backs away gently till they no longer fill the
view, whatever the distance says. And it only turns if the point straight ahead of it is no longer
in the middle of their box (`CLOSE_STEER_FROM`): while it is, they're in front of WallE, wherever
their box's middle is. Then it turns gently (`CLOSE_MAX_TURN`), easing back as it turns.

**When it loses them.** For the first second WallE carries on as they left: if they went out of
the left of the picture it turns left after them (right, right); if they were too close to see, it
backs up; if they vanished in the middle (someone in front?), it waits. Still lost after 1 second
(`LOST_SCAN_AFTER_S`), it stops for half a second, then scans for them, turning on the spot:
round towards the side they went, or, if it doesn't know, sweeping left and right, a little wider
each time, so it keeps coming back past where they were. It only ever locks back on to the same
person: their face, anywhere in the picture; or with no face in view, someone who looks like them
in three looks in a row and doesn't look (or have a face) more like someone else WallE remembers.
Anyone else it sees while scanning is ignored. Still lost after 10 seconds (`LOST_IDLE_AFTER_S`),
it stops and goes idle; press **X** to look for them and follow again.

### HuskyLens Follow (basic)

The HuskyLens finds things itself and only sends their boxes (no pictures), so this is much simpler
than Follow Person: it steers to keep the box in the middle, and keeps it the size it was when you
pressed A.

1. Setting up (once): plug it into an I2C port, set its Protocol to I2C (on the HuskyLens: General
   Settings), and add it in Configure Robot under that I2C bus as **HuskyLens**, named `huskylens`.
2. Pick what to follow with **X**: **People** (the HuskyLens's Object Recognition: point it at a person
   and press its learn button once, so "person" is ID 1; it follows the nearest person, anyone, not one
   particular person) or **Objects** (Object Tracking: frame the object in its square and press learn).
3. Stand them where you want them, press **PLAY**, then **A** to follow: WallE keeps them the size
   they look now. **D-pad up/down**: closer/farther. **B** (hold): stop. **A** again: drive by hand.

For people it goes by the box's width, not its height: the HuskyLens sits low and sees a short
picture, so a person 2 m away is already nearly the whole picture tall. It keeps pace with someone
walking (a power learnt while they stay too far), turns with the least power that turns the treads,
backs away gently, never drives towards something filling the view, and when it loses them: waits
1 s, then turns towards where they were (or sweeps left and right), and gives up after 10 s. On the
bench (60-degree view): standing still 13 cm off the distance, walking 32 to 48 cm, the same people
lost almost never, except someone walking right past at arm's length (10 s lost a run, where the
webcam code loses none).

### Testing without the robot

The WallE Simulator (in your home folder, `WallESim`, double-click `WallE Simulator.command`)
runs this exact code: `PersonTracker` and `FollowObject.Controller`, in a 3D world with a
simulated WallE, webcam and gamepad. Its tests "A person leads WallE around" (and the dim,
busy, brisk version) have a person walk a 6 m square for 20 seconds with people walking past.
The simulator remembers people in `WallESim/people.bin`.

The simulator's battery starts at 13 V (a fresh FTC battery) and sags as the motors draw current
(settings: "Battery charge", "Battery + wiring resistance"); motor power is a share of it, as on
the robot, so a flat battery makes WallE slower.

**Quick checks without the 3D simulator** (for testing changes; the 3D simulator is for you):
- `WallESim/tools/run-bench.sh`: the real `FollowObject.Controller` follows a person walking the
  same route, many times over, in a couple of seconds. WallE moves by the simulator's physics;
  what the camera would report is worked out from where everyone is, with the delays, errors and
  misses measured on recordings. It prints how long it lost them, bumps and how far behind it got.
- `WallESim/tools/run-vision.sh`: `PersonTracker` on recorded footage (`WallESim/testdata`),
  with the detector slowed to Control Hub speed: how often it kept the right person, and how far
  off the distance was.

It runs your vision code as slowly as the Control Hub would ("Control Hub speed", on by default),
4 times slower than one core of an Apple-silicon Mac. If your robot's "Camera" line on telemetry
shows fewer pictures a second than the simulator, raise "Control Hub is slower by" until they agree.
