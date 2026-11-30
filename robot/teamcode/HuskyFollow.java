package org.firstinspires.ftc.teamcode;

import com.qualcomm.hardware.dfrobot.HuskyLens;               // the HuskyLens camera (its own AI picks things out)
import com.qualcomm.robotcore.eventloop.opmode.LinearOpMode;
import com.qualcomm.robotcore.eventloop.opmode.TeleOp;
import com.qualcomm.robotcore.hardware.Gamepad;
import com.qualcomm.robotcore.util.Range;

import java.util.ArrayList;
import java.util.List;

/**
 * Follow a person or an object with the HuskyLens (basic). The HuskyLens finds things itself and tells us where their box
 * is (no pictures come over its wire), so this is much simpler than Follow Person with the webcam (FollowObject and
 * PersonTracker): it steers to keep the box in the middle, and drives to keep it the size it was when you started.
 *
 * Setting up (once): plug the HuskyLens into an I2C port on the Control Hub, set its Protocol to I2C (on the HuskyLens:
 * General Settings), and add it in Configure Robot, under that I2C bus, as "HuskyLens" named "huskylens".
 *
 * Teaching it (on the HuskyLens itself, any time):
 * - People: the OpMode switches it to Object Recognition. Point it at a person and press its learn button (the small
 *   button on top): "person" becomes ID 1. It then finds anyone (it knows people in general, not one person).
 * - Objects: the OpMode switches it to Object Tracking. Frame the object in the square on its screen and press learn.
 *   It then follows that object.
 *
 * Gamepad: X = people / objects (INIT or driving). A = follow on/off: WallE keeps it the size it is right now.
 * D-pad up/down = keep it bigger (closer) / smaller (farther). B (hold) = stop. Sticks = drive by hand.
 */
@TeleOp(name = "HuskyLens Follow", group = "WallE")
public class HuskyFollow extends LinearOpMode {

    // ===================== SETTINGS =====================

    /** Its name in Configure Robot. */
    public static final String DEVICE_NAME = "huskylens";
    /** The HuskyLens's picture size (its boxes are in these pixels). */
    public static final int WIDTH = 320, HEIGHT = 240;
    /** The ID it gives what you taught it (the first thing it learns is 1). */
    public static final int LEARNED_ID = 1;

    /** Don't turn while it's within this many pixels of the middle (so WallE doesn't keep making little turns). */
    public static final double MIDDLE_PIXELS = 30;
    /**
     * Turning: from the least power that turns WallE (treads need a firm push: see FollowObject's TURN_START_POWER, 0.4
     * standing still, 0.12 driving along) up to MAX_TURN at the edge of the picture.
     */
    public static final double TURN_START_STANDING = 0.4, TURN_START_MOVING = 0.12, MAX_TURN = 0.65;
    /** Within this fraction of the size you set, it's "there" and stops. */
    public static final double SIZE_TOLERANCE = 0.12;
    /**
     * Driving towards it: more the farther it is (FORWARD_GAIN times how much too small it looks), plus a power learnt
     * while it stays too far (KEEP_UP, per second), so WallE keeps pace with someone walking. Backing away: gently.
     */
    public static final double MAX_FORWARD = 0.9, MAX_BACK = 0.25, MIN_MOVE = 0.09, FORWARD_GAIN = 1.5, KEEP_UP = 0.4;
    /**
     * It fills most of the picture's width: too close to judge, so back away gently, never towards it. (How big it is
     * means its width for people: the HuskyLens sits low and sees a short picture, so a person 2 m away is already
     * nearly the whole picture tall, and their height hardly changes as they come closer.)
     */
    public static final double FILLS_VIEW = 0.7;
    /** Lost it: wait this long (s), then scan (turn on the spot towards where it was), and give up (stop) after this long. */
    public static final double LOST_SCAN_AFTER_S = 1.0, LOST_IDLE_AFTER_S = 10.0;
    public static final double SCAN_TURN = 0.4;

    /** What to follow, and which HuskyLens algorithm finds it. */
    public enum Mode {
        PEOPLE("People", HuskyLens.Algorithm.OBJECT_RECOGNITION),
        OBJECTS("Objects", HuskyLens.Algorithm.OBJECT_TRACKING);

        final String label;
        final HuskyLens.Algorithm algorithm;

        Mode(String label, HuskyLens.Algorithm algorithm) {
            this.label = label;
            this.algorithm = algorithm;
        }
    }

    /** One thing the HuskyLens sees: its box (middle, size) in HuskyLens pixels. */
    public static class Sighting {
        public final double x, y, width, height;

        public Sighting(double x, double y, double width, double height) {
            this.x = x;
            this.y = y;
            this.width = width;
            this.height = height;
        }
    }

    // ===================== THE OPMODE (just the hardware) =====================

    @Override
    public void runOpMode() {
        WallEDrive drive = new WallEDrive(hardwareMap);
        HuskyLens husky = hardwareMap.get(HuskyLens.class, DEVICE_NAME);
        Controller robot = new Controller(drive);
        boolean connected = husky.knock();
        Mode mode = Mode.PEOPLE;
        husky.selectAlgorithm(mode.algorithm);
        boolean xWas = false;

        while (opModeInInit()) {
            if (gamepad1.x && !xWas) {
                mode = mode == Mode.PEOPLE ? Mode.OBJECTS : Mode.PEOPLE;
                husky.selectAlgorithm(mode.algorithm);
            }
            xWas = gamepad1.x;
            telemetry.addLine(connected ? "HuskyLens: connected" : "HuskyLens: NOT FOUND (check its wire, I2C protocol, and Configure Robot: \"" + DEVICE_NAME + "\")");
            telemetry.addLine("Following: " + mode.label + " (X to switch)");
            telemetry.addLine(mode == Mode.PEOPLE
                    ? "Teach it once: point it at a person, press its learn button (\"person\" = ID 1)"
                    : "Teach it: frame the object in its square, press its learn button");
            Sighting s = connected ? pick(husky.blocks(), mode) : null;
            telemetry.addLine(s == null ? "Sees: nothing it was taught" : String.format("Sees it: %.0f px across, %.0f px tall", s.width, s.height));
            telemetry.update();
        }

        while (opModeIsActive()) {
            if (gamepad1.x && !xWas) {
                mode = mode == Mode.PEOPLE ? Mode.OBJECTS : Mode.PEOPLE;
                husky.selectAlgorithm(mode.algorithm);
                robot.stopFollowing();
            }
            xWas = gamepad1.x;
            Sighting s = connected ? pick(husky.blocks(), mode) : null;
            for (String line : robot.playLoop(gamepad1, s, mode)) {
                telemetry.addLine(line);
            }
            telemetry.update();
        }
        drive.stop();
    }

    /** The one to follow: the biggest thing with the taught ID (people: the nearest person). */
    static Sighting pick(HuskyLens.Block[] blocks, Mode mode) {
        HuskyLens.Block best = null;
        if (blocks != null) {
            for (HuskyLens.Block b : blocks) {
                if (b != null && b.id == LEARNED_ID && (best == null || b.width * b.height > best.width * best.height)) {
                    best = b;
                }
            }
        }
        return best == null ? null : new Sighting(best.x, best.y, best.width, best.height);
    }

    // ===================== THE DECISIONS (no hardware: the test bench runs these too) =====================

    public static class Controller {
        private final WallEDrive drive;
        private boolean following;
        private boolean idle;                     // gave up looking (LOST_IDLE_AFTER_S): stopped till A
        private double targetSize;                // keep its size (the box's height, or width if wider) at this (pixels)
        private double size;                      // its size now, smoothed
        private double lastX = WIDTH / 2.0;       // where it last was across the picture
        private long lostSince;                   // when it was lost (0 = it isn't)
        private boolean turning;                  // turning towards it last loop (keeps going till it's nearer the middle)
        private double keepUp;                    // power learnt to keep pace (see KEEP_UP)
        private double lastForward;
        private long lastLoop;
        private boolean aWas, upWas, downWas;

        public Controller(WallEDrive drive) {
            this.drive = drive;
        }

        public void stopFollowing() {
            following = false;
            drive.stop();
        }

        public boolean isFollowing() {
            return following;
        }

        /** One loop while driving. Returns the telemetry lines. */
        public List<String> playLoop(Gamepad g, Sighting s, Mode mode) {
            long now = FollowObject.Controller.clock.getAsLong();
            if (s != null) {
                double sizeNow = sizeOf(s, mode);
                size = size == 0 ? sizeNow : size + (sizeNow - size) * 0.4; // (smoothed: boxes jump about a little)
            }
            if (g.a && !aWas) {
                following = !following;
                idle = false;
                lostSince = 0;
                if (following) {
                    // Keep it the size it is now (or a sensible size if it's not in view: it'll drive till it is).
                    targetSize = s != null ? sizeOf(s, mode) : 0.3 * WIDTH;
                    size = targetSize;
                }
                drive.stop();
            }
            if (g.dpad_up && !upWas) targetSize = Math.min(0.6 * WIDTH, targetSize * 1.1);
            if (g.dpad_down && !downWas) targetSize = Math.max(10, targetSize / 1.1);
            aWas = g.a;
            upWas = g.dpad_up;
            downWas = g.dpad_down;

            String action;
            if (g.b) {
                drive.stop();
                action = "Stopped (B held)";
            } else if (following) {
                action = follow(s, now, mode);
            } else if (idle) {
                drive.stop();
                action = String.format("Idle: lost it for %.0f s (A = follow again)", LOST_IDLE_AFTER_S);
            } else {
                double speed = g.left_bumper ? 0.35 : 1.0;
                drive.tank(-g.left_stick_y * speed, -g.right_stick_y * speed);
                action = "Driving by hand (A = follow " + (mode == Mode.PEOPLE ? "the person" : "the object") + ")";
            }
            List<String> lines = new ArrayList<>();
            lines.add("Mode : " + action);
            lines.add("Following : " + mode.label + "  (X to switch)");
            lines.add(s == null ? "Sees : nothing it was taught"
                    : String.format("Sees it : %.0f px across, %.0f px tall (keeping it %.0f px)", s.width, s.height, targetSize));
            lines.add("A: follow on/off   D-pad up/down: closer/farther   B: stop");
            return lines;
        }

        /** How big it looks: a person, their width (see FILLS_VIEW); an object, its height or width, whichever is bigger. */
        private static double sizeOf(Sighting s, Mode mode) {
            return mode == Mode.PEOPLE ? s.width : Math.max(s.height, s.width);
        }

        private String follow(Sighting s, long now, Mode mode) {
            if (s == null) {
                return lookForIt(now);
            }
            lostSince = 0;
            lastX = s.x;

            double dt = lastLoop == 0 ? 0 : Math.min(0.2, (now - lastLoop) / 1e9);
            lastLoop = now;
            // Steering: towards it, unless it's near enough the middle (and once turning, till it's well back in).
            double off = s.x - WIDTH / 2.0;
            double turn = 0;
            if (Math.abs(off) > MIDDLE_PIXELS * (turning ? 0.5 : 1)) {
                double least = Math.abs(lastForward) < 0.1 ? TURN_START_STANDING : TURN_START_MOVING;
                turn = Math.signum(off) * (least + (MAX_TURN - least) * Math.min(1, Math.abs(off) / (WIDTH / 2.0)));
            }
            turning = turn != 0;

            // Distance: bigger than it should be = too close, smaller = too far.
            double ratio = targetSize / Math.max(1, size); // (> 1: too far)
            boolean fills = s.width > FILLS_VIEW * WIDTH || (mode == Mode.OBJECTS && s.height > 0.9 * HEIGHT);
            double forward = 0;
            String action = "There";
            if (fills) {
                forward = -MAX_BACK * 0.6; // (so close it fills the view: its size says nothing more; ease away)
                turn *= 0.5;
                action = "Very close - backing up gently";
            } else if (ratio > 1 + SIZE_TOLERANCE) {
                forward = Math.min(MAX_FORWARD, MIN_MOVE + keepUp + FORWARD_GAIN * (ratio - 1));
                action = String.format("Following (%.0f%% power)", forward * 100);
            } else if (ratio > 1 - SIZE_TOLERANCE && keepUp > 0) {
                forward = keepUp * Range.clip((ratio - (1 - SIZE_TOLERANCE)) / SIZE_TOLERANCE, 0, 1); // (about right: keep pace)
                action = String.format("Keeping pace (%.0f%% power)", forward * 100);
            } else if (ratio < 1 - SIZE_TOLERANCE) {
                forward = -Math.min(MAX_BACK, MIN_MOVE + 0.5 * (1 - ratio));
                action = "Too close - backing up";
            }
            // (The pace learnt: grows while it stays too far, shrinks when it's too close, so it settles at their speed.)
            keepUp = Range.clip(keepUp + KEEP_UP * (ratio - 1) * dt, 0, 0.7);
            // Off to one side: turning first (keeping it in view matters more than the distance), above all while backing
            // away from someone walking past close by.
            if (Math.abs(off) > 0.6 * WIDTH / 2 || (forward < 0 && Math.abs(off) > MIDDLE_PIXELS)) {
                forward *= 0.5;
            }
            if (Math.abs(forward) + Math.abs(turn) > 1) {
                forward = Math.signum(forward) * (1 - Math.abs(turn));
            }
            lastForward = forward;
            drive.tank(forward + turn, forward - turn);
            return action;
        }

        /** Lost it: wait a moment, then turn on the spot towards where it was; give up after LOST_IDLE_AFTER_S. */
        private String lookForIt(long now) {
            if (lostSince == 0) {
                lostSince = now;
                lastForward = 0;
                lastLoop = 0;
                keepUp = 0;
            }
            double lostFor = (now - lostSince) / 1e9;
            if (lostFor >= LOST_IDLE_AFTER_S) {
                drive.stop();
                following = false;
                idle = true;
                return "Lost it - gave up (A = follow again)";
            }
            if (lostFor < LOST_SCAN_AFTER_S) {
                drive.stop();
                return "Lost it - waiting a moment";
            }
            // Near the edge when lost: it went that way, keep turning that way. Otherwise sweep: 1 s towards the side it was
            // last on, 2 s back, 3 s the first way... so WallE keeps coming back past where it was, looking wider each time.
            int way = lastX < WIDTH / 2.0 ? -1 : 1;
            if (Math.abs(lastX - WIDTH / 2.0) < 0.2 * WIDTH) {
                double t = lostFor - LOST_SCAN_AFTER_S;
                int leg = 1;
                while (t > leg) {
                    t -= leg;
                    leg++;
                }
                way = leg % 2 == 1 ? way : -way;
            }
            drive.tank(way * SCAN_TURN, -way * SCAN_TURN);
            return String.format("Lost it - turning %s to find it (giving up in %.0f s)", way < 0 ? "left" : "right",
                    Math.ceil(LOST_IDLE_AFTER_S - lostFor));
        }
    }
}
