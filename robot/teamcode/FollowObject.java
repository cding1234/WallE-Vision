package org.firstinspires.ftc.teamcode;

import android.util.Size;                                      // camera resolution

import com.qualcomm.robotcore.eventloop.opmode.LinearOpMode;
import com.qualcomm.robotcore.eventloop.opmode.TeleOp;
import com.qualcomm.robotcore.hardware.Gamepad;
import com.qualcomm.robotcore.hardware.VoltageSensor;
import com.qualcomm.robotcore.util.Range;                     // keeps numbers between limits

import org.firstinspires.ftc.robotcore.external.hardware.camera.WebcamName;
import org.firstinspires.ftc.vision.VisionPortal;             // FTC's camera system

import java.util.ArrayList;
import java.util.List;

/**
 * Follows a person you choose, keeping PERSON_STOP_DISTANCE_CM from them, using the webcam in WallE's left eye.
 * Like the laptop app: everyone in view gets a white box; you pick one. No calibration.
 *
 * SETUP (once): plug the webcam into the Control Hub, and on the Driver Station
 * Configure Robot > Scan, and name it "Webcam 1".
 *
 * HOW TO USE IT:
 *   1. Select "Follow Person" and press INIT. Open the camera view on the Driver Station
 *      (the 3-dot menu > Camera Stream) to see what the robot sees. Everyone in view has a white box.
 *   2. One person has a yellow box: whoever is nearest the middle. LB/RB (or D-pad left/right) moves the
 *      yellow box to the next person left or right. Press A to follow them: their box turns green, and
 *      their distance shows on telemetry. (The Driver Station can't send taps on the camera picture to the robot, so it's buttons.)
 *   3. Press PLAY. Drive with the sticks like WallE. Press X: WallE follows them, keeping the stop distance,
 *      and keeps up as they walk. Press X again to drive by hand.
 *      If they go out of view on the LEFT, WallE turns left to find them; on the RIGHT, right. If they vanish
 *      in the middle of the picture (someone walked in front of them), WallE waits, then turns to look.
 *   4. D-pad up/down while driving: stop 5 cm farther/closer (left bumper: 1 cm).
 *      D-pad left/right: move the yellow box to someone else, A: follow them instead.
 *      B = stop (hold it), Y = forget them.
 *   5. Everyone WallE meets is remembered and labelled ("Person 1", "Person 2", ...), like the laptop app does
 *      with faces, even after WallE is switched off. Hold BACK for 2 seconds during INIT to forget everyone.
 *
 * All the decisions are in Controller (below), which the WallE Simulator runs too. (The class keeps its old
 * name, FollowObject, so the simulator finds it; following objects is switched off for now.)
 */
@TeleOp(name = "Follow Person", group = "Robot")
public class FollowObject extends LinearOpMode {

    // ===================== SETTINGS (change these to tune it) =====================

    /**
     * Keep this far from the person (cm). Change it with the D-pad while driving. From WallE's eye (73 cm up) a person
     * nearer than about 1.4 m shows only from the hips down: their feet are out of view, and their distance is less
     * exact. From 1.6 m their feet are in view.
     */
    public static final double PERSON_STOP_DISTANCE_CM = 160;
    public static final double MIN_STOP_DISTANCE_CM = 100;
    public static final double MAX_STOP_DISTANCE_CM = 300;
    public static final double STOP_DISTANCE_STEP_CM = 5;     // 1 cm while holding the left bumper

    /**
     * Fastest forward speed while following. People walk at 0.8 to 1.4 m/s, so WallE must be able to keep up: with
     * 312 rpm motors and 104 mm wheels, 0.8 is about 1.35 m/s. (It slows down as it gets near the stop distance.)
     */
    public static final double MAX_PERSON_FOLLOW_POWER = 0.8;
    /**
     * Fallen well behind (the gap bigger than CATCH_UP_CM): up to this much, to catch up before they walk out of view
     * at a corner. (Full power is about 1.7 m/s: faster than people walk.)
     */
    public static final double CATCH_UP_POWER = 1.0;
    public static final double CATCH_UP_CM = 100;

    /** Start slowing down this far beyond the stop distance (they keep moving). */
    public static final double PERSON_SLOW_DOWN_CM = 80;

    /**
     * "Arrived" within this much of the stop distance, and back up when nearer by more than PERSON_TOO_CLOSE_CM.
     * Their distance is measured to within about 5% (8 cm at 1.6 m), and people sway, so a tighter band would just
     * make WallE shuffle back and forth. (Letting them come 25 cm closer before backing was tried, to put following them
     * before keeping the distance: on the bench WallE then got within half a metre of someone who stopped suddenly.)
     */
    public static final double PERSON_CLOSE_ENOUGH_CM = 10;
    public static final double PERSON_TOO_CLOSE_CM = 15;

    /**
     * Backing away from someone who's too close: slowly. Up to GENTLE_BACK_POWER while it's less than GENTLE_BACK_CM
     * too close, rising to PERSON_BACK_UP_POWER only when they're so close (under about 1 m) that the camera only sees
     * their legs and can hardly make them out.
     */
    public static final double GENTLE_BACK_POWER = 0.15;
    public static final double GENTLE_BACK_CM = 35;
    public static final double PERSON_BACK_UP_POWER = 0.3;
    /**
     * UP CLOSE. WallE's eye is low and the webcam's view narrow, so up close a person fills most of the picture: their
     * box's middle jumps about, and their distance is only a rough guess (only their legs and middle are in view). So:
     * - When their box is wider than FILLS_VIEW of the picture (smoothed), WallE never drives towards them, and backs
     *   away gently until they no longer fill the view, whatever the distance says.
     * - Steering while close (filling the view, or backing away): as long as the point straight ahead of WallE is inside
     *   the middle of their box (more than CLOSE_STEER_FROM of its width in from either side), they're in front of it,
     *   and it doesn't turn at all. Past that, a gentle turn (at most CLOSE_MAX_TURN), till straight ahead is
     *   CLOSE_STEER_UNTIL in from their side again. Standing still the treads would lurch round (TURN_START_POWER), so
     *   it eases back a little while it turns: moving treads turn gently.
     */
    public static final double FILLS_VIEW = 0.5;
    public static final double CLOSE_STEER_FROM = 0.15;
    public static final double CLOSE_STEER_UNTIL = 0.3;
    public static final double CLOSE_MAX_TURN = 0.3;
    /** Near them and standing still, turn while creeping at this power (see the steering in Controller). */
    public static final double CREEP_POWER = 0.14;
    public static final boolean CREEP_TO_TURN = !Boolean.getBoolean("t.noCreep");
    /**
     * Backing away from someone who doesn't fill the view: only steer if they're this far off to one side (-1..1 across
     * the picture, smoothed), and then more the farther off they are (BACKING_TURN_GAIN), up to BACKING_MAX_TURN: enough
     * to keep them in the picture, without swinging round after every jump of their box...
     */
    public static final double BACKING_TURN_OFFSET = 0.15;
    public static final double BACKING_TURN_GAIN = 0.6;
    public static final double BACKING_MAX_TURN = 0.35;
    /**
     * ...but if they're heading out of the picture (smoothed, farther off than BACKING_STEADY_WITHIN; or right now,
     * farther off than BACKING_STEADY_NOW: someone stepping quickly to the side), it turns normally to keep them in
     * view, though never harder than MAX_TURN_POWER while backing.
     */
    public static final double BACKING_STEADY_WITHIN = 0.35;
    public static final double BACKING_STEADY_NOW = 0.4;
    /** Backing power changes by at most this much a second, so it eases back instead of jerking. */
    public static final double BACKING_RAMP = 1.2;
    /** Lost them while too close: back straight away at this power (until LOST_SCAN_AFTER_S), to bring them back into view. */
    public static final double BACK_TO_SEE_POWER = 0.25;

    /**
     * ADAPTIVE SPEED. WallE doesn't just drive harder the farther away they are: it matches their speed.
     * KEEP_UP learns how much power it takes to keep pace (it grows while the gap stays too big, and
     * shrinks when the gap is too small, so a walking person gets a steady speed and a stopped one gets
     * none); BRAKE slows it down while the gap is closing fast, so it doesn't overshoot.
     */
    public static final double KEEP_UP = 0.005;   // power per cm of gap, per second
    public static final double BRAKE = 0.0025;    // power per cm/s the gap is opening
    public static final double BRAKE_CLOSING = 0.0025; // ... closing (more: they may have stopped)
    public static final double KEEP_UP_FADE = 0.3; // the learnt power fades by this much a second
    /**
     * MATCHING THEIR SPEED. How fast they're walking = how fast WallE is going + how fast the gap is opening. WallE
     * drives at the power for that speed straight away (and KEEP_UP only trims what's left), so when they speed up,
     * slow down or stop, it does too, without first falling behind or closing in. WALLE_TOP_SPEED_CM_S is how fast WallE
     * goes at full power on a full battery: measure it on WallE (drive straight at full power, time it over 3 m).
     */
    public static final double WALLE_TOP_SPEED_CM_S = 150;
    /**
     * The camera's pictures are a moment old, so the gap changes a little later than WallE's power does: WallE's own
     * speed is smoothed over OWN_TAU (longer than the gap's half second) to line the two up. Slower than
     * STILL_BELOW_CM_S they count as standing (the distance wobbles a little even when nobody moves).
     */
    static final double OWN_TAU = 1.2;
    static final double STILL_BELOW_CM_S = 15;
    /**
     * THE BATTERY. A motor's speed goes with the battery's voltage, so as the battery runs down (or sags while the motors
     * pull hard) every power is raised to make up for it: power x NOMINAL_VOLTS / battery volts (by at most 30%).
     */
    public static final double NOMINAL_VOLTS = 12.5;

    /** Less power than this doesn't move WallE at all (friction), so it's the least it uses to close a gap. */
    public static final double MIN_MOVE_POWER = 0.09;
    /** Strongest turn while steering toward them (0..1). */
    public static final double MAX_TURN_POWER = 0.55;
    /** ...rising to this when they're near the edge of the picture (more than 0.6 of the way out), so they stay in view. */
    public static final double EDGE_TURN_POWER = 0.8;

    /**
     * TREADS AND TURNING. Treads grip the floor until pushed hard enough, then break loose and slide: below a
     * certain power WallE hardly turns at all, and at that power it lurches round. So steering starts at the
     * least power that actually turns it: TURN_START_POWER standing still, less once it's driving along (the
     * treads are already moving). Measure both on WallE: raise the power until it just starts to turn
     * (the simulator, with tank treads on foam tiles: about 0.4 standing, 0.12 driving).
     */
    public static final double TURN_START_POWER = 0.4;
    public static final double TURN_START_POWER_MOVING = 0.12;
    /** Steer by where they will be this long from now (seconds): stops WallE swinging past them. */
    public static final double TURN_LEAD_S = 0.35;

    /**
     * Don't steer if they're within this many pixels of straight ahead (twice that while WallE is standing still): they
     * don't have to be exactly in the middle, so WallE doesn't keep making little turns. Once it's turning, it turns till
     * they're within STEER_UNTIL of that (so it doesn't stop and start).
     */
    public static final int CENTER_TOLERANCE_PIXELS = 60;
    public static final double STEER_UNTIL = 0.5;
    /**
     * The steering was tuned with a 70-degree webcam. A wider one (PersonTracker.CAMERA_FOV_DEG) shows the same angle
     * fewer pixels off the middle, so offsets are scaled by this to steer the same.
     */
    public static final double FOV_SCALE = Math.tan(Math.toRadians(PersonTracker.CAMERA_FOV_DEG / 2)) / Math.tan(Math.toRadians(35));
    /** Lost them close up, well off to one side (more than this, -1..1): they went that way (they leave the picture before reaching its edge). */
    public static final double LOST_TO_SIDE = 0.4;

    /**
     * They went out of view on one side while following: turn that way at this power
     * (0 = never turn to look)...
     */
    public static final double SEARCH_TURN_POWER = 0.45; // (more than TURN_START_POWER, or it won't turn)
    /**
     * Lost them for this long (seconds): stop, then scan for them, turning on the spot (towards the side they went, or
     * were last on). Until then WallE carries on as they left: turning after them if they walked out of one side,
     * backing up if they were too close to see, or else waiting where it is. It only ever locks back on to the same
     * person (PersonTracker checks their face and body), never anyone else it sees while scanning.
     */
    public static final double LOST_SCAN_AFTER_S = 1.0;
    /** The stop before scanning (seconds): a still picture for the camera to look for them in. */
    public static final double STOP_BEFORE_SCAN_S = 0.5;
    /**
     * Scanning when it doesn't know which way they went (they vanished in the middle): sweep towards the side they were
     * last on for this long (seconds), then back the other way, each sweep this much longer, so it keeps coming back past
     * where they were (they're most likely to show up there again) while looking wider each time. If they went off one
     * side, it just keeps turning that way.
     */
    public static final double SCAN_SWEEP_S = 1.0;
    /** Still lost after this long (seconds): stop scanning and go idle. Press X to follow them again. */
    public static final double LOST_IDLE_AFTER_S = 10.0;


    // ===================== THE OPMODE (just the hardware) =====================

    @Override
    public void runOpMode() {
        WallEDrive drive = new WallEDrive(hardwareMap);
        PersonTracker tracker = new PersonTracker(hardwareMap.appContext);
        VisionPortal camera = new VisionPortal.Builder()
                .setCamera(hardwareMap.get(WebcamName.class, "Webcam 1"))
                .setCameraResolution(new Size(640, 480))
                .addProcessor(tracker)
                .build();
        Controller robot = new Controller(drive, tracker);
        if (hardwareMap.voltageSensor.iterator().hasNext()) {
            VoltageSensor battery = hardwareMap.voltageSensor.iterator().next();
            robot.setBattery(battery::getVoltage);
        }

        while (opModeInInit()) {
            show(robot.initLoop(gamepad1), camera);
            sleep(20);
        }
        // The camera view is only needed to choose someone. Drawing it costs the Control Hub time that the tracker
        // needs, so it's off while driving: more pictures a second get looked at.
        camera.stopLiveView();
        try {
            while (opModeIsActive()) {
                show(robot.playLoop(gamepad1), camera);
                sleep(10);
            }
        } finally {
            drive.stop();
            camera.close();
            tracker.close();
        }
    }

    private void show(List<String> lines, VisionPortal camera) {
        for (String line : lines) {
            telemetry.addLine(line);
        }
        telemetry.addLine(cameraLine(String.valueOf(camera.getCameraState()), camera.getFps()));
        telemetry.update();
    }

    public static String cameraLine(String state, double fps) {
        return String.format("Camera : %s, %.0f pictures/sec", state, fps);
    }

    // ===================== EVERYTHING ELSE (the WallE Simulator runs this too) =====================

    /** What WallE does each time round the loop, given the gamepad. Returns the telemetry lines. */
    public static class Controller {
        /** The time (nanoseconds). On the robot, the real clock; a test bench can run its own, faster than real time. */
        public static java.util.function.LongSupplier clock = System::nanoTime;

        private final WallEDrive drive;
        private final PersonTracker tracker;
        private boolean following;
        private boolean idle;                      // gave up looking for them (LOST_IDLE_AFTER_S): stopped till X
        private double stopDistanceCm = PERSON_STOP_DISTANCE_CM;
        private long lostSinceNanos;               // when the object was lost while following (0 = it isn't)
        private int scanDirection;                 // which way to scan for them (-1 left, 1 right, 0 = not decided)
        // Adaptive speed: how fast the gap is changing (cm/s, + = opening), and the power learnt to keep pace.
        private double lastDistanceCm;
        private long lastSeenNanos;
        private double gapRateCmS;
        private double keepUpPower;
        private double lastOffset;                 // where the object was across the picture (-1..1), and how fast
        private double offsetRate;                 // that's changing (per second), for steering
        private boolean aWas, xWas, yWas, upWas, downWas, leftWas, rightWas, lbWas, rbWas; // last loop's buttons, to spot new presses
        private long backSinceNanos;               // when BACK was pressed (0 = it isn't)
        private boolean steering;                  // turning toward them last loop (keeps turning till they're nearer the middle)
        private boolean backingUp;                 // backing away from someone too close (till properly back)
        private double fill;                       // how much of the picture's width their box fills, smoothed
        private double smoothOffset;               // where they are across the picture, smoothed
        private double lastAcross;                 // where they were across the picture (-1..1, not scaled like lastOffset)
        private double lastForward;                // last loop's forward power
        private double ownSpeedCmS;                // how fast WallE is going (from its power), smoothed like gapRateCmS
        private double theirSpeedCmS;              // how fast they're walking (WallE's speed + how fast the gap opens)
        private java.util.function.DoubleSupplier batteryVolts = () -> NOMINAL_VOLTS;

        /** Where to read the battery's voltage (the Control Hub's voltage sensor). */
        public void setBattery(java.util.function.DoubleSupplier volts) {
            batteryVolts = volts;
        }

        public Controller(WallEDrive drive, PersonTracker tracker) {
            this.drive = drive;
            this.tracker = tracker;
        }

        /** Before PLAY: pick someone with the bumpers and follow them with A. The robot doesn't move. */
        public List<String> initLoop(Gamepad g) {
            tracker.setHighlightVisible(true);
            // LB/RB (or D-pad left/right): move the yellow box to the next person. A: follow them.
            if ((g.left_bumper && !lbWas) || (g.dpad_left && !leftWas)) tracker.highlightNext(-1);
            if ((g.right_bumper && !rbWas) || (g.dpad_right && !rightWas)) tracker.highlightNext(1);
            if (g.a && !aWas) tracker.choosePerson();
            if (g.y && !yWas) tracker.forgetPerson();
            // Hold BACK for 2 seconds: forget everyone WallE remembers.
            long now = clock.getAsLong();
            if (!g.back) {
                backSinceNanos = 0;
            } else if (backSinceNanos == 0) {
                backSinceNanos = now;
            } else if (now - backSinceNanos > 2_000_000_000L) {
                tracker.forgetEveryone();
                backSinceNanos = Long.MAX_VALUE; // (once per hold)
            }
            remember(g);

            List<String> lines = new ArrayList<>();
            lines.add("1. Everyone in view has a white box, with who they are (" + tracker.peopleInView() + " now)");
            lines.add("2. The yellow box is on one of them: LB/RB moves it to the next person");
            lines.add("3. Press A to follow them (Y to forget them)");
            if (!tracker.getMessage().isEmpty()) {
                lines.add("   -> " + tracker.getMessage());
            }
            lines.add(personLine(tracker.getTarget(), tracker.followedLabel()));
            lines.add("Remembered : " + tracker.peopleRemembered() + " people  (hold BACK 2 s to forget everyone)");
            addProblem(lines);
            return lines;
        }

        /** After PLAY: drive by hand, or follow the object (X). */
        public List<String> playLoop(Gamepad g) {
            tracker.setHighlightVisible(true); // (D-pad left/right and A still pick someone else while driving)
            if (g.x && !xWas) {
                following = !following;
                idle = false;
                lostSinceNanos = 0;
                drive.stop();
                lastSeenNanos = 0;
                keepUpPower = 0;
                ownSpeedCmS = 0;
                theirSpeedCmS = 0;
                gapRateCmS = 0;
            }
            if (g.dpad_left && !leftWas) tracker.highlightNext(-1);
            if (g.dpad_right && !rightWas) tracker.highlightNext(1);
            if (g.a && !aWas) tracker.choosePerson();
            if (g.y && !yWas) {
                tracker.forgetPerson();
                following = false;
                idle = false;
            }
            double step = g.left_bumper ? 1 : STOP_DISTANCE_STEP_CM;
            if (g.dpad_up && !upWas) changeStopDistance(step);
            if (g.dpad_down && !downWas) changeStopDistance(-step);
            remember(g);

            PersonTracker.Target target = tracker.getTarget();
            String action;
            if (g.b) {
                drive.stop();
                action = "Stopped (B held)";
            } else if (following) {
                action = followTarget(target);
            } else if (idle) {
                drive.stop();
                action = String.format("Idle: lost them for %.0f s (X = look for them and follow again)", LOST_IDLE_AFTER_S);
            } else {
                double speed = g.left_bumper ? 0.35 : 1.0; // drive by hand, exactly like WallE
                drive.tank(-g.left_stick_y * speed, -g.right_stick_y * speed);
                action = "Driving by hand (X = follow them)";
            }
            List<String> lines = new ArrayList<>();
            lines.add("Mode : " + action);
            lines.add(String.format("Stop distance : %.0f cm  (D-pad up/down to change)", stopDistanceCm));
            lines.add(personLine(target, tracker.followedLabel()));
            lines.add("X: follow on/off   B: stop   Y: forget them   D-pad left/right + A: follow someone else");
            addProblem(lines);
            return lines;
        }

        public boolean isFollowing() {
            return following;
        }

        public double stopDistance() {
            return stopDistanceCm;
        }

        /** Makes the stop distance bigger (positive) or smaller (negative), within the limits. */
        public void changeStopDistance(double changeCm) {
            stopDistanceCm = Range.clip(stopDistanceCm + changeCm, MIN_STOP_DISTANCE_CM, MAX_STOP_DISTANCE_CM);
        }

        private void remember(Gamepad g) {
            aWas = g.a;
            xWas = g.x;
            yWas = g.y;
            upWas = g.dpad_up;
            downWas = g.dpad_down;
            leftWas = g.dpad_left;
            rightWas = g.dpad_right;
            lbWas = g.left_bumper;
            rbWas = g.right_bumper;
        }

        /** One step of following them. Returns what the robot is doing. */
        private String followTarget(PersonTracker.Target target) {
            if (!target.seen) {
                lastSeenNanos = 0; // start the speed afresh when they're seen again
                offsetRate = 0;
                steering = false;
                keepUpPower = 0;
                ownSpeedCmS = 0;
                theirSpeedCmS = 0;
                gapRateCmS = 0;
                return lookForThem(target);
            }
            // Where they are: -1 = left edge of the picture, 1 = right edge (0 = straight ahead of WallE).
            // (across: how far across the picture, for whether they're near its edge. offset: the same as an angle, as it
            // would be on the 70-degree webcam all the steering was tuned with, so a wider camera steers the same.)
            double across = (target.centerX - target.straightAheadX) / (target.frameWidth / 2.0);
            double offset = across * FOV_SCALE;
            lastAcross = across;
            lostSinceNanos = 0;

            // Speed: adaptive (see KEEP_UP and BRAKE). How fast is the gap changing? (Smoothed over about
            // half a second: the distance only changes when the camera measures it.)
            double gap = target.distanceCm - stopDistanceCm;
            long now = clock.getAsLong();
            double dt = lastSeenNanos == 0 ? 0 : Math.min(0.2, (now - lastSeenNanos) / 1e9);
            // How much of the picture they fill (smoothed: up close their box jumps about).
            double boxWidth = Math.max(0, target.boxRight - target.boxLeft);
            fill = dt == 0 ? boxWidth / target.frameWidth : fill + (boxWidth / target.frameWidth - fill) * Math.min(1, dt / 0.3);
            boolean fills = fill > FILLS_VIEW;
            if (dt > 0) {
                double rate = (target.distanceCm - lastDistanceCm) / dt;
                gapRateCmS += (rate - gapRateCmS) * dt / (0.5 + dt);
                // (WallE's own speed, smoothed the same way, so the two line up in time.)
                double own = WALLE_TOP_SPEED_CM_S * Math.signum(lastForward)
                        * Math.max(0, (Math.abs(lastForward) - MIN_MOVE_POWER) / (1 - MIN_MOVE_POWER));
                ownSpeedCmS += (own - ownSpeedCmS) * dt / (OWN_TAU + dt);
                theirSpeedCmS = Range.clip(ownSpeedCmS + gapRateCmS, 0, 250);
            }
            lastDistanceCm = target.distanceCm;
            lastSeenNanos = now;

            // (It also fades a little all the time, so it only stays up while the gap keeps saying it's needed:
            // a wrong distance can't keep WallE speeding up.)
            // (Fastest: MAX_PERSON_FOLLOW_POWER near them, rising to CATCH_UP_POWER as WallE falls further behind.)
            double fastest = MAX_PERSON_FOLLOW_POWER + (CATCH_UP_POWER - MAX_PERSON_FOLLOW_POWER) * Range.clip(gap / CATCH_UP_CM - 1, 0, 1);
            // The power that matches their speed, and a trim learnt on top (for what the speed estimate gets wrong).
            double theirPace = Range.clip((theirSpeedCmS - STILL_BELOW_CM_S) / STILL_BELOW_CM_S, 0, 1)
                    * (MIN_MOVE_POWER + (1 - MIN_MOVE_POWER) * theirSpeedCmS / WALLE_TOP_SPEED_CM_S);
            keepUpPower = Range.clip(keepUpPower * (1 - KEEP_UP_FADE * dt) + KEEP_UP * gap * dt, -0.3, 0.3);
            double forward = 0;
            String action = "Arrived: " + (int) stopDistanceCm + " cm away";
            if (gap > PERSON_CLOSE_ENOUGH_CM) {
                // The power that keeps pace, plus more the bigger the gap, less while the gap is closing fast.
                forward = Range.clip(theirPace + keepUpPower + MAX_PERSON_FOLLOW_POWER * gap / PERSON_SLOW_DOWN_CM
                        + (gapRateCmS < 0 ? BRAKE_CLOSING : BRAKE) * gapRateCmS, 0, fastest);
                if (forward > 0 && forward < MIN_MOVE_POWER) {
                    forward = MIN_MOVE_POWER;
                }
                action = String.format("Following the person (%.0f%% power)", forward * 100);
            } else if (-gap > PERSON_TOO_CLOSE_CM || (backingUp && -gap > PERSON_CLOSE_ENOUGH_CM / 2)) {
                // Too close: back away, and keep going till we're properly back at the stop distance (not stop-start).
                keepUpPower = 0;
                backingUp = true;
                // (Gently while only a little too close; harder only when so close the camera can hardly make them out.)
                double tooClose = -gap - PERSON_TOO_CLOSE_CM;
                forward = -(tooClose < GENTLE_BACK_CM
                        ? MIN_MOVE_POWER + (GENTLE_BACK_POWER - MIN_MOVE_POWER) * Math.max(0, tooClose) / GENTLE_BACK_CM
                        : GENTLE_BACK_POWER + (PERSON_BACK_UP_POWER - GENTLE_BACK_POWER) * Math.min(1, (tooClose - GENTLE_BACK_CM) / 30));
                action = "Too close - backing up";
            } else if (theirPace > 0 && !fills) {
                // About right, and they're walking: keep pace. (Less and less once WallE is nearer than the stop distance:
                // they may be stopping, and the camera only shows it a moment later.)
                forward = Range.clip((theirPace + keepUpPower) * Range.clip(1 + gap / PERSON_TOO_CLOSE_CM, 0, 1)
                        + BRAKE_CLOSING * Math.min(0, gapRateCmS), 0, fastest);
            }
            if (fills) {
                // So close they fill the view: the distance can't be trusted. Never towards them; gently away.
                keepUpPower = 0;
                backingUp = true;
                forward = Math.min(forward, -GENTLE_BACK_POWER);
                action = "Very close - backing up gently";
            }
            if (gap > -PERSON_CLOSE_ENOUGH_CM / 2 && !fills) {
                backingUp = false;
            }
            // Steering: turn toward them, unless they're nearly straight ahead. Treads need a firm push to turn (see
            // TURN_START_POWER): start from the least power that turns WallE, plus more the farther off they are.
            // Standing still, that turn is a lurch, so only for more than a small miss.
            double offCentre = Math.abs(offset) * 320; // (pixels on the 640-wide, 70-degree webcam CENTER_TOLERANCE_PIXELS is for)
            boolean standing = Math.abs(forward) < 0.1;
            // Once the treads break loose WallE swings round fast, and the camera's pictures are a moment old:
            // steering until they're in the middle would swing past them. So steer by where they're heading
            // (TURN_LEAD_S from now): if they're already on the way to the middle, stop turning and let the swing finish.
            if (dt > 0) {
                offsetRate += ((offset - lastOffset) / dt - offsetRate) * dt / (0.15 + dt);
            }
            lastOffset = offset;
            double heading = offset + offsetRate * TURN_LEAD_S;
            boolean comingToMiddle = Math.signum(heading) != Math.signum(offset) || Math.abs(heading) < 0.3 * Math.abs(offset);
            double turn = 0;
            smoothOffset += (offset - smoothOffset) * Math.min(1, dt / 0.5);
            if (fills && boxWidth > 1) {
                // Close (see FILLS_VIEW): in front of WallE as long as straight ahead is inside the middle of their box.
                double inside = (target.straightAheadX - target.boxLeft) / boxWidth; // (0 = their left side, 1 = right)
                double edge = steering ? CLOSE_STEER_UNTIL : CLOSE_STEER_FROM;
                if (inside < edge || inside > 1 - edge) {
                    double how = Range.clip((inside < 0.5 ? edge - inside : inside - (1 - edge)) / 0.5, 0, 1);
                    turn = (inside < 0.5 ? 1 : -1) * (TURN_START_POWER_MOVING + (CLOSE_MAX_TURN - TURN_START_POWER_MOVING) * how);
                    if (forward > -MIN_MOVE_POWER) {
                        forward = -1.5 * MIN_MOVE_POWER; // (ease back while turning: moving treads turn gently, standing ones lurch)
                    }
                }
            } else if (backingUp && Math.abs(smoothOffset) < BACKING_STEADY_WITHIN && Math.abs(across) < BACKING_STEADY_NOW) {
                // Backing away from someone near the middle of the picture: steady, no swinging round after every jump of
                // their box. Only a gentle nudge if they're clearly off to one side.
                if (Math.abs(smoothOffset) > BACKING_TURN_OFFSET) {
                    turn = Math.signum(smoothOffset) * Math.min(BACKING_MAX_TURN,
                            TURN_START_POWER_MOVING + BACKING_TURN_GAIN * (Math.abs(smoothOffset) - BACKING_TURN_OFFSET));
                }
            } else if (offCentre > CENTER_TOLERANCE_PIXELS * (standing ? 2 : 1) * (steering ? STEER_UNTIL : 1) && !comingToMiddle) {
                double least = standing ? TURN_START_POWER : TURN_START_POWER_MOVING;
                // (The hard edge turn only when they're well away: up close a small step to the side puts them far
                // off-centre, and a hard turn swings right past them.)
                double most = backingUp || gap < PERSON_SLOW_DOWN_CM / 2 ? MAX_TURN_POWER
                        : MAX_TURN_POWER + (EDGE_TURN_POWER - MAX_TURN_POWER) * Range.clip((Math.abs(across) - 0.6) / 0.3, 0, 1);
                if (standing && CREEP_TO_TURN && gap <= PERSON_CLOSE_ENOUGH_CM && gap > -PERSON_SLOW_DOWN_CM / 2) {
                    // At (or a little inside) the stop distance and standing still: standing treads only turn at
                    // TURN_START_POWER, and then lurch round past them. So creep back a little and turn with moving
                    // treads: gently. (Only ever back: someone stepping aside seems farther, and creeping towards them
                    // brought WallE within half a metre on the bench.)
                    forward = -CREEP_POWER;
                    least = TURN_START_POWER_MOVING;
                }
                turn = Math.signum(offset) * (least + (most - least) * Math.min(1, Math.abs(heading)));
            }
            steering = turn != 0;
            // Backing: ease the power up and down, rather than jerking.
            if (forward < 0 || lastForward < 0) {
                forward = Range.clip(forward, lastForward - BACKING_RAMP * dt, lastForward + BACKING_RAMP * dt);
            }
            lastForward = forward;
            // Make up for the battery (see NOMINAL_VOLTS).
            double volts = batteryVolts.getAsDouble();
            double boost = volts > 6 ? Range.clip(NOMINAL_VOLTS / volts, 0.85, 1.3) : 1;
            forward *= boost;
            turn *= boost;
            // Never so much forward power that a side is asked for more than full power: the motors can't give more, so
            // the turn would be cut off, and at speed WallE would hardly turn at all while they walked out of the picture.
            if (Math.abs(forward) + Math.abs(turn) > 1) {
                forward = Math.signum(forward) * (1 - Math.abs(turn));
            }
            // Positive turn steers right: left side faster, right side slower.
            drive.tank(forward + turn, forward - turn);
            return action;
        }

        /**
         * Can't see them. For the first LOST_SCAN_AFTER_S, carry on as they left: if they went out of view on the left,
         * turn left after them; on the right, right; too close to see, back up; vanished in the middle (someone in front
         * of them?), wait. Still lost after that: stop for STOP_BEFORE_SCAN_S, then scan for them, turning on the spot
         * towards the side they went (or were last on). Following carries on by itself as soon as they're seen again,
         * and PersonTracker only locks back on to them, not anyone else. Lost for LOST_IDLE_AFTER_S: go idle.
         */
        private String lookForThem(PersonTracker.Target target) {
            if (!target.known) {
                drive.stop();
                return "No one chosen - stopped (LB/RB to pick someone, then A)";
            }
            long now = clock.getAsLong();
            if (lostSinceNanos == 0) {
                lostSinceNanos = now;
                scanDirection = 0;
            }
            double lostForS = (now - lostSinceNanos) / 1e9;
            if (lostForS >= LOST_IDLE_AFTER_S) {
                drive.stop();
                following = false;
                idle = true;
                lostSinceNanos = 0;
                return String.format("Idle: lost them for %.0f s (X = look for them and follow again)", LOST_IDLE_AFTER_S);
            }
            int direction = target.exitSide; // -1 = they went off to the left, 1 = right, 0 = don't know
            if (scanDirection == 0 && direction != 0) {
                scanDirection = direction; // (the side they went: scan that way, even once the guess says they're back in the middle)
            }
            if (direction == 0 && Math.abs(lastAcross) > LOST_TO_SIDE) {
                direction = lastOffset < 0 ? -1 : 1; // (close up they leave the picture before reaching its edge: well off to one side = that way)
                if (scanDirection == 0) scanDirection = direction;
            }
            if (lostForS < LOST_SCAN_AFTER_S) {
                // Lost them while they were too close (only their legs in view: the camera can't make them out)? They're
                // right in front: back straight away slowly, rather than spin round.
                if (direction == 0 && lastDistanceCm < stopDistanceCm - PERSON_TOO_CLOSE_CM) {
                    drive.tank(-BACK_TO_SEE_POWER, -BACK_TO_SEE_POWER);
                    return "Too close to see them - backing up";
                }
                if (direction != 0 && SEARCH_TURN_POWER > 0) {
                    drive.tank(direction * SEARCH_TURN_POWER, -direction * SEARCH_TURN_POWER);
                    return "They went off to the " + (direction < 0 ? "left" : "right") + " - turning after them";
                }
                drive.stop();
                return "Lost them - waiting a moment for them";
            }
            if (lostForS < LOST_SCAN_AFTER_S + STOP_BEFORE_SCAN_S || SEARCH_TURN_POWER <= 0) {
                drive.stop();
                return String.format("Lost them for %.0f s - stopped, looking", lostForS);
            }
            int turn = scanDirection;
            if (turn == 0) { // (sweep: SCAN_SWEEP_S one way, twice that back, three times that the first way again...)
                double t = lostForS - LOST_SCAN_AFTER_S - STOP_BEFORE_SCAN_S;
                int leg = 1;
                while (t > leg * SCAN_SWEEP_S) {
                    t -= leg * SCAN_SWEEP_S;
                    leg++;
                }
                turn = (lastOffset < 0 ? -1 : 1) * (leg % 2 == 1 ? 1 : -1);
            }
            drive.tank(turn * SEARCH_TURN_POWER, -turn * SEARCH_TURN_POWER);
            return String.format("Lost them - scanning %s for them only (idle in %.0f s)", turn < 0 ? "left" : "right",
                    Math.ceil(LOST_IDLE_AFTER_S - lostForS));
        }

        /** If the camera code hit a problem, say so (it keeps going, but you should know). */
        private void addProblem(List<String> lines) {
            String problem = tracker.getLastError();
            if (problem != null) {
                lines.add("Camera code problem: " + problem);
            }
        }

        private static String personLine(PersonTracker.Target t, String who) {
            String name = who.isEmpty() ? "Person" : who;
            if (t.seen) {
                return String.format("%s : %d cm away (looks %d%% like them)", name, Math.round(t.distanceCm), Math.round(t.match * 100));
            }
            return name + " : " + (t.known ? "Lost them - looking..." : "No one chosen");
        }
    }
}
