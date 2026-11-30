package org.firstinspires.ftc.teamcode;

import com.qualcomm.robotcore.hardware.Gamepad;

import java.lang.reflect.Field;
import java.util.ArrayDeque;
import java.util.Locale;
import java.util.Random;

/**
 * A fast test bench for following a person, without graphics (the 3D simulator is for you; this is for quick checks).
 *
 * The real FollowObject.Controller drives WallE. WallE moves by the same physics as the 3D simulator (four
 * gearmotors, treads that stick then slide, the battery sagging under load), ported here. The person walks the
 * simulator's "leads WallE around" route; others walk across between them now and then.
 *
 * The camera isn't rendered: what PersonTracker would report is worked out from where everyone really is, with the
 * delays, errors and misses measured on recordings (a look every LOOK_S seconds that's LOOK_S old when it arrives,
 * distance off by DIST_ERR, the detector missing them now and then, held while someone's in front of them, lost
 * when they leave the picture). It runs many times faster than real time.
 *
 * Run: see run-bench.sh next to this file.
 */
public class FollowBench {

    // ----- the camera, as PersonTracker behaves on recordings -----
    static double LOOK_S = 0.3;          // the Control Hub's detector: a look about every 0.3 s
    static double DIST_ERR = 0.05;       // distance error of one look (fraction)
    static double MISS = 0.05;
    static final double CLOSE_DIST_ERR = 0.3; // (within 60 cm only their legs and middle are in view: the distance is a rough guess)           // chance the detector misses them in a look
    static final double FOV = Math.toRadians(Double.parseDouble(System.getProperty("fov", "70"))); // (-Dfov=120: an ultrawide camera; give the tracker -Dwalle.fovDeg too)
    static final double FOCAL = 320 / Math.tan(FOV / 2);
    /** Nearer than this only their hips and legs are in the picture (0.9 m at 70 degrees; a wider camera sees more of them: it scales with how high it sees). */
    static final double LEGS_ONLY_M = 0.9 * Math.tan(Math.atan(Math.tan(Math.toRadians(35)) * 0.75)) / Math.tan(Math.atan(Math.tan(FOV / 2) * 0.75));
    static final double HOLD_S = 0.75;   // kept this long without a look finding them...
    static final double FLOW_HOLD_S = 5; // ...or this long while points on them are followed (in view)
    static final double HIDDEN_S = 3;    // held this long while someone's in front of them

    // ----- WallE (the 3D simulator's defaults) -----
    static final double MASS = 12, TRACK = 0.38, WHEEL_R = 0.052, LENGTH = 0.45;
    static final double CAM_FORWARD = 0.2, CAM_LEFT = 0.10;
    static double BATTERY_V = 13, BATTERY_OHMS = 0.06;
    static final double LATENCY_S = 0.03;
    static final double ROBOT_R = 0.28, PERSON_R = 0.2;

    // ----- the world -----
    double time;
    double rx, rz, heading;              // WallE (forward is -z at heading 0)
    double vF, vR, wz, ax;               // body speeds in WallE's frame
    final double[] wm = new double[4], ww = new double[4], gap = new double[4];
    double amps;
    double battery = BATTERY_V;
    double px, pz, pYaw;                 // the person
    double qx, qz;                       // someone walking past (qActive)
    boolean qActive;
    double qT, qDirX, qDirZ, qStartX, qStartZ, nextPasser;
    int corner = -1, cornersDone;
    double cornerWait;
    double walkSpeed;
    double hideFrom = -1, hideFor = 0; // the detector can't find them at all from hideFrom for hideFor seconds (gone behind something)
    double[] lostLog = {-1, -1, -1, -1, -1, 0}; // after hiding: lost at, stopped at, scanning from, found again at, idle at, moved while idle (s)
    /** Zig-zag: side to side (4 m across), 1.5 m further away each time. */
    static final double[][] ZIGZAG = new double[30][];
    static {
        for (int i = 0; i < ZIGZAG.length; i++) {
            ZIGZAG[i] = new double[] {i % 2 == 0 ? 2 : -2, -1 - 1.5 * i};
        }
    }
    String pattern = "";       // "stopgo": walks 4 s, stops 2 s; "varies": speeds up and slows down (0.5 to 1.5 times)
    boolean approach;          // the person walks straight up to WallE, stops about 80 cm away and sways
    boolean reached;
    double walked;
    double standX;
    double centreNoise;        // where the camera thinks their middle is, off by this (pixels): up close only part of them is in view
    double turnWhileBacking, backingS, lastTurnSign;
    int swings;
    double spinS;
    double fastestBack;        // fastest WallE backed away (m/s)
    int turnStarts;            // times WallE started turning while it could see them
    int reversals;             // turned one way, then the other within a second: it overshot
    double lastTurnAt = -9, lastTurnDir;
    boolean wasTurning;
    double passerEvery;
    final Random rnd;
    int bumps;               // WallE ran into the person it's following
    int passerBumps;         // someone walking past walked into WallE
    double lastBump = -9;

    // the camera's state
    double nextLook, lookAge;
    final ArrayDeque<double[]> pending = new ArrayDeque<>(); // looks in progress: {arrive at, seen?, distance then, centre then}
    double lastFound = -99, hiddenSince = -1, outSince = -1;
    boolean seen = true;
    double measuredAt = 1, measuredDist = 200; // a look's distance, and the true distance then (to carry it forward)
    double lastAngle;
    int exitSide;

    final ArrayDeque<double[]> commands = new ArrayDeque<>();
    double cmdL, cmdR;

    FollowBench(long seed, double walkSpeed, double passerEvery) {
        rnd = new Random(seed);
        this.walkSpeed = walkSpeed;
        this.passerEvery = passerEvery;
        nextPasser = passerEvery > 0 ? 2 + rnd.nextDouble() * passerEvery : 1e9;
        px = 0;
        pz = 0;
        pYaw = 0;
        rx = 0;
        rz = 2.0 + 0.12 + CAM_FORWARD + LENGTH / 2; // the person 2 m from WallE's eye, WallE facing them
        heading = 0;
    }

    // ===================== THE PERSON AND PASSERS-BY =====================

    void movePeople(double dt, boolean walking) {
        if (walking && approach) {
            double dx = rx - px, dz = rz - pz, d = Math.hypot(dx, dz);
            double front = d - LENGTH / 2 - 0.12;
            double stopAt = pattern.equals("close40") ? 0.4 : 0.8;
            if (!reached && front > stopAt && walked < 1.8) {
                double step = Math.min(front - stopAt, 0.8 * dt);
                px += dx / d * step;
                pz += dz / d * step;
                walked += step;
            } else { // (standing close: swaying a little side to side, as people do)
                if (!reached) {
                    reached = true;
                    standX = px;
                }
                px = standX + 0.05 * Math.sin(time * 2);
            }
        } else if (walking) {
            double[][] corners = pattern.equals("zigzag") // (back and forth across in front of WallE, further away each time)
                    ? ZIGZAG
                    : pattern.equals("tight") ? new double[][] {{1.5, 1.5}, {1.5, -1.5}, {-1.5, -1.5}, {-1.5, 1.5}} // (sharp turns)
                    : pattern.equals("sidestep") ? new double[][] {{1.5, 0}, {-1.5, 0}} // (quick steps to the side, close up)
                    : new double[][] {{3, 3}, {3, -3}, {-3, -3}, {-3, 3}};
            if (corner < 0) { // the corner most nearly straight ahead of WallE
                double fx = -Math.sin(heading), fz = -Math.cos(heading), best = -9;
                for (int i = 0; i < corners.length; i++) {
                    double dx = corners[i][0] - px, dz = corners[i][1] - pz, d = Math.hypot(dx, dz);
                    double dot = (dx * fx + dz * fz) / d;
                    if (dot > best) {
                        best = dot;
                        corner = i;
                    }
                }
            }
            if (cornerWait > 0) {
                cornerWait -= dt;
            } else {
                double dx = corners[corner][0] - px, dz = corners[corner][1] - pz, d = Math.hypot(dx, dz);
                if (d < 0.05) {
                    cornersDone++;
                    if (cornersDone % 2 == 0) {
                        cornerWait = 1.5;
                    }
                    corner = (corner + 1) % corners.length;
                } else {
                    double speed = walkSpeed;
                    if (pattern.equals("stopgo")) {
                        speed = time % 6 < 4 ? walkSpeed : 0;
                    } else if (pattern.equals("varies")) {
                        speed = walkSpeed * (1 + 0.5 * Math.sin(2 * Math.PI * time / 7));
                    }
                    double step = Math.min(d, speed * dt);
                    double sx = dx / d * step, sz = dz / d * step;
                    // (People walk round WallE rather than into it: no step towards it once they're nearly touching.)
                    double tx = rx - px, tz = rz - pz, td = Math.hypot(tx, tz);
                    double towards = (sx * tx + sz * tz) / Math.max(1e-6, td);
                    if (td < ROBOT_R + PERSON_R + 0.25 && towards > 0) {
                        sx -= towards * tx / td;
                        sz -= towards * tz / td;
                    }
                    px += sx;
                    pz += sz;
                    pYaw = Math.atan2(dx, dz);
                }
            }
        }
        if (!qActive && time >= nextPasser) { // someone walks across, halfway between WallE and them
            double mx = (rx + px) / 2, mz = (rz + pz) / 2, alongX = px - rx, alongZ = pz - rz, l = Math.hypot(alongX, alongZ);
            qDirX = -alongZ / l;
            qDirZ = alongX / l;
            if (rnd.nextBoolean()) {
                qDirX = -qDirX;
                qDirZ = -qDirZ;
            }
            qStartX = mx - 3 * qDirX;
            qStartZ = mz - 3 * qDirZ;
            qT = 0;
            qActive = true;
        }
        if (qActive) {
            qT += dt;
            qx = qStartX + qDirX * qT * 1.15;
            qz = qStartZ + qDirZ * qT * 1.15;
            if (qT * 1.15 > 6) {
                qActive = false;
                nextPasser = time + passerEvery;
            }
        }
    }

    // ===================== WHAT THE CAMERA REPORTS =====================

    /** {centre distance (m), angle from straight ahead (rad, + = right), visible?, someone in front?} */
    double[] lookAtPerson() {
        double fx = -Math.sin(heading), fz = -Math.cos(heading), rgx = Math.cos(heading), rgz = -Math.sin(heading);
        double lx = rx + fx * (LENGTH / 2) - rgx * CAM_LEFT, lz = rz + fz * (LENGTH / 2) - rgz * CAM_LEFT;
        double dx = px - lx, dz = pz - lz;
        double ahead = dx * fx + dz * fz, right = dx * rgx + dz * rgz;
        double d = Math.hypot(dx, dz), angle = Math.atan2(right, ahead);
        boolean visible = ahead > 0.3 && Math.abs(angle) < FOV / 2 - Math.atan(0.15 / Math.max(0.3, d));
        boolean blocked = false;
        if (qActive) {
            double qdx = qx - lx, qdz = qz - lz, qAhead = qdx * fx + qdz * fz;
            double qAngle = Math.atan2(qdx * rgx + qdz * rgz, qAhead);
            double qd = Math.hypot(qdx, qdz);
            blocked = qAhead > 0.2 && qd < d && Math.abs(qAngle - angle) < Math.atan(0.25 / qd) + Math.atan(0.1 / d);
        }
        return new double[] {d, angle, visible ? 1 : 0, blocked ? 1 : 0};
    }

    PersonTracker.Target camera(double[] view) {
        double d = view[0], angle = view[1];
        boolean visible = view[2] > 0, blocked = view[3] > 0;
        if (hideFrom >= 0 && time >= hideFrom && time < hideFrom + hideFor) {
            visible = false; // (gone: behind a wall, round a corner)
            blocked = false;
        }
        double front = d - 0.12;
        // The detector's looks: each sees the picture as it was when it started, and arrives LOOK_S later.
        if (time >= nextLook) {
            // (Closer than about 0.9 m only their hips and legs are in the picture, and the detector rarely finds them.)
            boolean found = visible && !blocked && rnd.nextDouble() > (front < LEGS_ONLY_M ? 0.9 : MISS);
            pending.add(new double[] {time + LOOK_S, found ? 1 : 0, front * (1 + (front < 0.6 ? CLOSE_DIST_ERR : DIST_ERR) * rnd.nextGaussian()), front});
            // Up close, only part of them is in the picture (hips and hands), so where their box's middle is jumps about.
            centreNoise = (front < 1.0 ? 60 : front < 1.4 ? 25 : 5) * rnd.nextGaussian();
            nextLook = time + LOOK_S;
        }
        while (!pending.isEmpty() && pending.peek()[0] <= time) {
            double[] look = pending.poll();
            if (look[1] > 0) {
                lastFound = time;
                hiddenSince = -1;
                measuredDist = look[2];
                measuredAt = look[3];
                if (!seen) { // found again, by their clothes
                    seen = true;
                }
            } else if (seen && blocked && hiddenSince < 0) {
                hiddenSince = time;
            }
        }
        if (visible) {
            outSince = -1;
            lastAngle = angle;
        } else if (outSince < 0) {
            outSince = time;
        }
        if (seen) {
            boolean held = time - lastFound < HOLD_S
                    || (visible && !blocked && time - lastFound < FLOW_HOLD_S) // (points on them: optical flow)
                    || (hiddenSince >= 0 && time - hiddenSince < HIDDEN_S);
            if (!held || (outSince >= 0 && time - outSince > 0.3)) {
                seen = false;
                exitSide = !visible && Math.abs(lastAngle) > FOV / 2 - 0.15 ? (lastAngle < 0 ? -1 : 1) : 0;
            }
        }
        double centerX = 320 + FOCAL * Math.tan(Math.max(-1.2, Math.min(1.2, lastAngle))) + centreNoise;
        // Between looks, their points carry the distance along with how much bigger or smaller they get.
        double distCm = 100 * measuredDist * (visible && !blocked ? front / measuredAt : 1);
        double ahead = 320 + FOCAL * (CAM_LEFT * 100) / Math.max(distCm, 10);
        // Their box: about half a metre across (arms and all), cut off by the sides of the picture up close.
        double half = FOCAL * 0.25 / Math.max(0.2, measuredDist * (visible && !blocked ? front / measuredAt : 1));
        return new PersonTracker.Target(seen, centerX, distCm, 640, ahead, true, 0.9, seen ? 0 : exitSide,
                Math.max(0, centerX - half), Math.min(640, centerX + half));
    }

    /** -Dhusky=true: run HuskyFollow (the HuskyLens OpMode) instead of Follow Person. */
    static final boolean HUSKY = Boolean.getBoolean("husky");

    /** What the HuskyLens would report: their box in its 320 x 240 picture (the part of them in view, top to bottom). */
    static HuskyFollow.Sighting huskySees(PersonTracker.Target t) {
        double d = Math.max(0.2, t.distanceCm / 100 + 0.12), vHalf = Math.atan(Math.tan(FOV / 2) * 0.75);
        double up = Math.min(Math.atan((1.7 - PersonTracker.CAMERA_HEIGHT_CM / 100) / d), vHalf), down = Math.min(Math.atan(PersonTracker.CAMERA_HEIGHT_CM / 100 / d), vHalf);
        double height = FOCAL / 2 * (Math.tan(up) + Math.tan(down));
        return new HuskyFollow.Sighting(t.centerX / 2, 120, (t.boxRight - t.boxLeft) / 2, height);
    }

    // ===================== WALLE'S PHYSICS (as the 3D simulator) =====================

    void physics(double h) {
        while (!commands.isEmpty() && commands.peek()[0] <= time - LATENCY_S) {
            double[] c = commands.poll();
            cmdL = c[1];
            cmdR = c[2];
        }
        double g = 9.81, r = WHEEL_R, L = LENGTH;
        double wheelX = TRACK / 2, Iz = MASS * (L * L + TRACK * TRACK) / 12, N = MASS * g / 4;
        double wFree = 312 / 60.0 * 2 * Math.PI, stallNm = 2.38, stallA = 9.2, freeA = 0.25;
        double Jm = 4.5e-6 * 19.2 * 19.2 + 0.0001, Jw = 0.5 * 0.15 * r * r + 0.00005;
        double backlash = Math.toRadians(1.5) / 2, mu = 0.95, rollC = 0.045;
        double contactZ = (L / 2 - r) / 2, s0 = 0.008, staticGrip = 1.3, breakAway = 0.04, cgHeight = 0.25, wheelbase = 2 * contactZ;
        double vBatt = Math.max(6, BATTERY_V - amps * BATTERY_OHMS);
        battery += (vBatt - battery) * 0.01; // (what the Control Hub's voltage sensor reads, a little smoothed)
        double Fx = 0, Fz = 0, Tq = 0, a = 0;
        int[] side = {-1, -1, 1, 1}, front = {-1, 1, -1, 1};
        for (int i = 0; i < 4; i++) {
            double p = side[i] < 0 ? cmdL : cmdR;
            double drive = p * vBatt / 12 - wm[i] / wFree;
            double tauM = stallNm * drive;
            double iMotor = stallA * drive;
            a += Math.abs(p) * iMotor * Math.signum(p == 0 ? 1 : p) + freeA * Math.abs(p);
            double fric = 0.05 * stallNm + 0.002;
            if (Math.abs(wm[i]) < 0.05 && Math.abs(tauM) <= fric) {
                tauM = 0;
                wm[i] *= 0.5;
            } else {
                tauM -= fric * Math.signum(wm[i] != 0 ? wm[i] : tauM);
            }
            double pxw = side[i] * wheelX, pzw = front[i] * contactZ;
            double gF = vF - wz * pxw, gR = vR - wz * pzw;
            double sF = gF - ww[i] * r, sR = gR;
            double Nw = Math.max(0, N + front[i] * MASS * ax * cgHeight / (2 * wheelbase));
            double mag = Math.hypot(sF, sR) + 1e-9, sat = Math.min(1, mag / s0) / mag;
            double muNow = mu * (1 + (staticGrip - 1) * Math.exp(-Math.pow(mag / breakAway, 2)));
            double fF = -muNow * Nw * sat * sF, fR = -muNow * Nw * sat * sR;
            fF -= rollC * Nw * Math.tanh(gF / 0.02);
            double tauW = -fF * r;
            if ((Math.abs(gap[i]) >= backlash - 1e-9 && Math.signum(gap[i] == 0 ? 1 : gap[i]) * (tauM / Jm - tauW / Jw) >= -1e-9)) {
                double alpha = (tauM + tauW) / (Jm + Jw);
                double wNew = (Jm * wm[i] + Jw * ww[i]) / (Jm + Jw) + alpha * h;
                wm[i] = wNew;
                ww[i] = wNew;
            } else {
                wm[i] += tauM / Jm * h;
                ww[i] += tauW / Jw * h;
                gap[i] += (wm[i] - ww[i]) * h;
                if (Math.abs(gap[i]) > backlash) {
                    gap[i] = Math.signum(gap[i]) * backlash;
                    double wNew = (Jm * wm[i] + Jw * ww[i]) / (Jm + Jw);
                    wm[i] = wNew;
                    ww[i] = wNew;
                }
            }
            Fz += fF;
            Fx += fR;
            Tq += -fF * pxw - fR * pzw;
        }
        for (int[] pair : new int[][] {{0, 1}, {2, 3}}) { // a tread joins its front and back motors
            double avg = (ww[pair[0]] + ww[pair[1]]) / 2;
            ww[pair[0]] = ww[pair[1]] = avg;
            if (gap[pair[0]] == gap[pair[1]]) {
                double m = (wm[pair[0]] + wm[pair[1]]) / 2;
                wm[pair[0]] = wm[pair[1]] = m;
            }
        }
        amps = Math.max(0, a);
        ax = 0.99 * ax + 0.01 * (Fz / MASS);
        vF += (Fz / MASS + wz * vR) * h;
        vR += (Fx / MASS - wz * vF) * h;
        wz += Tq / Iz * h;
        double ch = Math.cos(heading), sh = Math.sin(heading);
        double ox = rx, oz = rz, oh = heading;
        heading -= wz * h;
        rx += (-sh * vF + ch * vR) * h;
        rz += (-ch * vF - sh * vR) * h;
        boolean hitThem = Math.hypot(rx - px, rz - pz) < ROBOT_R + PERSON_R;
        boolean hitPasser = qActive && Math.hypot(rx - qx, rz - qz) < ROBOT_R + PERSON_R;
        boolean hit = hitThem || hitPasser;
        if (hit) {
            rx = ox;
            rz = oz;
            heading = oh;
            vF = vR = wz = 0;
            for (int i = 0; i < 4; i++) {
                ww[i] *= 0.2;
            }
            if (time - lastBump > 0.6) {
                if (hitThem) {
                    bumps++;
                } else {
                    passerBumps++;
                }
            }
            lastBump = time;
        }
    }

    // ===================== ONE RUN =====================

    static final sun.misc.Unsafe UNSAFE = unsafe();

    double[] run(double seconds) throws Exception {
        SimDrive drive = (SimDrive) UNSAFE.allocateInstance(SimDrive.class);
        PersonTracker tracker = (PersonTracker) UNSAFE.allocateInstance(PersonTracker.class);
        Field latest = PersonTracker.class.getDeclaredField("latest");
        latest.setAccessible(true);
        FollowObject.Controller.clock = () -> (long) (time * 1e9);
        FollowObject.Controller robot = new FollowObject.Controller(drive, tracker);
        if (!Boolean.getBoolean("noBattery")) {
            try { // (only if the controller can read the battery: an older copy can't)
                FollowObject.Controller.class.getMethod("setBattery", java.util.function.DoubleSupplier.class).invoke(robot, (java.util.function.DoubleSupplier) () -> battery);
            } catch (NoSuchMethodException e) {
                // fine
            }
        }
        Gamepad pad = new Gamepad();
        double loop = 0.02, phys = 0.0002, nextLoop = 0;
        double seenS = 0, lostS = 0, gapSq = 0, gapN = 0, nearest = 99, farthest = 0, followedS = 0;
        boolean started = false;
        int losses = 0;
        boolean wasSeen = true;
        double stopCm = HUSKY ? 200 : FollowObject.PERSON_STOP_DISTANCE_CM; // (HuskyLens: keeps them the size they were at the start, 2 m)
        HuskyFollow.Controller husky = HUSKY ? new HuskyFollow.Controller(drive) : null;
        while (time < seconds) {
            if (time >= nextLoop) {
                nextLoop += loop;
                double[] view = lookAtPerson();
                PersonTracker.Target t = camera(view);
                latest.set(tracker, t);
                if (husky != null) { // (the HuskyLens instead: press A once to follow; it reports the box it sees, 320 x 240)
                    pad.a = !started && t.seen; // (press A once it sees them)
                    husky.playLoop(pad, t.seen ? huskySees(t) : null, HuskyFollow.Mode.PEOPLE);
                    if (!pad.a && !started) {
                        time += phys;
                        continue;
                    }
                } else {
                    pad.x = !started; // press X once: follow
                    robot.playLoop(pad);
                }
                started = true;
                commands.add(new double[] {time, drive.left, drive.right});
                if (hideFrom >= 0 && time >= hideFrom) { // (what WallE does once they're gone)
                    boolean still = drive.left == 0 && drive.right == 0;
                    if (lostLog[0] < 0 && !t.seen) lostLog[0] = time;
                    if (lostLog[0] >= 0 && lostLog[1] < 0 && still && time - lostLog[0] > 0.9) lostLog[1] = time;
                    if (lostLog[1] >= 0 && lostLog[2] < 0 && Math.abs(drive.left - drive.right) > 0.3) lostLog[2] = time;
                    if (lostLog[0] >= 0 && lostLog[3] < 0 && t.seen && time >= hideFrom + hideFor) lostLog[3] = time;
                    if (lostLog[4] < 0 && !(husky != null ? husky.isFollowing() : robot.isFollowing())) lostLog[4] = time;
                    if (lostLog[4] >= 0 && !still) lostLog[5] += loop;
                }
                if (!t.seen && Math.abs(drive.left - drive.right) > 0.3) {
                    spinS += loop; // (turning on the spot to look for them)
                }
                boolean turning = Math.abs(drive.left - drive.right) > 0.15;
                if (turning && !wasTurning && t.seen && time > 1) {
                    turnStarts++;
                }
                if (turning && t.seen && time > 1) {
                    double dir = Math.signum(drive.left - drive.right);
                    if (lastTurnDir != 0 && dir != lastTurnDir && time - lastTurnAt < 1) {
                        reversals++;
                    }
                    lastTurnDir = dir;
                    lastTurnAt = time;
                }
                wasTurning = turning;
                if (-vF > fastestBack) {
                    fastestBack = -vF;
                }
                if (drive.left + drive.right < -0.05) { // backing up: how much is it turning, and swinging back and forth?
                    backingS += loop;
                    turnWhileBacking += Math.abs(Math.toDegrees(wz)) * loop;
                    double sign = Math.signum(drive.left - drive.right);
                    if (sign != 0 && lastTurnSign != 0 && sign != lastTurnSign) {
                        swings++;
                    }
                    if (sign != 0) {
                        lastTurnSign = sign;
                    }
                }
                double front = view[0] - 0.12;
                if (TRACE && Math.round(time / loop) % 10 == 0) {
                    System.out.printf(Locale.US, "t %5.1f  gap %5.0f cm  angle %+5.0f deg  seen %-5b  speed %4.2f m/s  turn %+5.0f deg/s  power %+.2f %+.2f  %s%n",
                            time, front * 100 - stopCm, Math.toDegrees(view[1]), t.seen, vF, Math.toDegrees(wz), drive.left, drive.right, cornerWait > 0 ? "(waiting at a corner)" : "");
                }
                if (time > 1) {
                    followedS += loop;
                    if (t.seen) {
                        seenS += loop;
                        double err = front * 100 - stopCm;
                        if (cornerWait > 0 || time > 3) {
                            gapSq += err * err;
                            gapN++;
                        }
                    } else {
                        lostS += loop;
                    }
                    if (wasSeen && !t.seen) {
                        losses++;
                    }
                    wasSeen = t.seen;
                    nearest = Math.min(nearest, front);
                    farthest = Math.max(farthest, front);
                }
            }
            movePeople(phys, started);
            physics(phys);
            time += phys;
        }
        if (walkSpeed == 0) { // standing: where it stopped, not how it got there
            double[] v = lookAtPerson();
            gapSq = Math.pow((v[0] - 0.12) * 100 - stopCm, 2);
            gapN = 1;
        }
        return new double[] {lostS, losses, bumps, Math.sqrt(gapSq / Math.max(1, gapN)), nearest * 100, farthest * 100, passerBumps,
                backingS, turnWhileBacking / Math.max(0.01, backingS), swings, spinS, fastestBack, turnStarts, reversals};
    }

    private static sun.misc.Unsafe unsafe() {
        try {
            Field f = sun.misc.Unsafe.class.getDeclaredField("theUnsafe");
            f.setAccessible(true);
            return (sun.misc.Unsafe) f.get(null);
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException(e);
        }
    }

    // ===================== THE SCENARIOS =====================

    static boolean TRACE = Boolean.getBoolean("trace");

    public static void main(String[] args) throws Exception {
        if (TRACE) {
            MISS = 0.05;
            FollowBench b = new FollowBench(Long.getLong("seed", 1), Double.parseDouble(System.getProperty("speed", "1.2")), 0);
            b.approach = Boolean.getBoolean("approach");
            b.pattern = System.getProperty("pattern", "");
            b.run(Double.parseDouble(System.getProperty("secs", "20")));
            return;
        }
        int seeds = args.length > 0 ? Integer.parseInt(args[0]) : 10;
        double seconds = args.length > 1 ? Double.parseDouble(args[1]) : 30;
        Object[][] scenarios = {
                // name, walking speed (m/s), someone walks past every (s), detector misses, battery (V)
                {"stands still (set from 2 m)", 0.0, 0.0, 0.05, 13.0},
                {"walks up close (80 cm) and stands", -1.0, 0.0, 0.05, 13.0},
                {"walks right up (40 cm) and stands, swaying", -1.0, 0.0, 0.05, 13.0, "close40"},
                {"walks 0.8 m/s", 0.8, 0.0, 0.05, 13.0},
                {"walks 1.2 m/s, people walk past", 1.2, 5.0, 0.05, 13.0},
                {"walks 1.4 m/s, people walk past, dim (misses 30%)", 1.4, 4.0, 0.30, 13.0},
                {"walks 1.2 m/s, flat battery (12 V)", 1.2, 0.0, 0.05, 12.0},
                {"walks 1.2 m/s, stops 2 s every 6 s", 1.2, 0.0, 0.05, 13.0, "stopgo"},
                {"speeds up and slows down (0.5-1.5 m/s)", 1.0, 0.0, 0.05, 13.0, "varies"},
                {"zig-zags across the picture, 1.2 m/s", 1.2, 0.0, 0.05, 13.0, "zigzag"},
                {"tight square (3 m), sharp turns, 1.2 m/s", 1.2, 0.0, 0.05, 13.0, "tight"},
                {"steps quickly to the side (3 m at 1.4 m/s), close", 1.4, 0.0, 0.05, 13.0, "sidestep"},
        };
        long start = System.nanoTime();
        System.out.printf(Locale.US, "%-52s %8s %7s %6s %9s %9s %9s %6s %9s%n", "scenario (" + seeds + " runs of " + (int) seconds + " s)",
                "lost s", "losses", "bumps", "gap rms", "nearest", "farthest", "turns", "overshot");
        System.out.println("  (bumps: WallE ran into them; someone walking past walking into WallE isn't counted. turns: times it started turning while it could see them; overshot: turned back the other way within a second)");
        for (Object[] sc : scenarios) {
            double[] sum = new double[14];
            double nearest = 999, farthest = 0;
            for (int s = 0; s < seeds; s++) {
                MISS = (double) sc[3];
                BATTERY_V = (double) sc[4];
                FollowBench b = new FollowBench(s * 7919L + 1, Math.abs((double) sc[1]), (double) sc[2]);
                b.approach = (double) sc[1] < 0;
                b.pattern = sc.length > 5 ? (String) sc[5] : "";
                double[] r = b.run(seconds);
                for (int k = 0; k < 4; k++) {
                    sum[k] += r[k];
                }
                sum[6] += r[6];
                sum[7] += r[7];
                sum[8] += r[8];
                sum[9] += r[9];
                sum[10] += r[10];
                sum[11] = Math.max(sum[11], r[11]);
                sum[12] += r[12];
                sum[13] += r[13];
                nearest = Math.min(nearest, r[4]);
                farthest = Math.max(farthest, r[5]);
            }
            System.out.printf(Locale.US, "%-52s %8.1f %7.1f %6.1f %7.0fcm %7.0fcm %7.0fcm %6.1f %9.1f%n", sc[0], sum[0] / seeds, sum[1] / seeds,
                    sum[2] / seeds, sum[3] / seeds, nearest, farthest, sum[12] / seeds, sum[13] / seeds);
            if (sum[7] > 0) System.out.printf(Locale.US, "    (backing off %.1f s a run, at most %.2f m/s: turning %.0f deg/s on average, swinging left-right %.1f times; spinning to look for them %.1f s)%n", sum[7] / seeds, sum[11], sum[8] / seeds, sum[9] / seeds, sum[10] / seeds);
            if (sum[6] > 0) System.out.printf(Locale.US, "    (passers-by walked into WallE %.1f times a run)%n", sum[6] / seeds);
        }
        // Losing them: gone for a moment (back after 3 s), and gone for good.
        System.out.println("they're gone (the camera can't find them) from 10 s:");
        for (double gone : new double[] {3, 999}) {
            double[] sum = new double[6];
            int[] n = new int[6];
            for (int s = 0; s < seeds; s++) {
                MISS = 0.05;
                BATTERY_V = 13.0;
                FollowBench b = new FollowBench(s * 7919L + 1, 0.8, 0);
                b.hideFrom = 10;
                b.hideFor = gone;
                b.run(gone > 100 ? 30 : 25);
                for (int k = 0; k < 6; k++) {
                    if (k == 5 || b.lostLog[k] >= 0) {
                        sum[k] += k == 5 || k == 0 ? b.lostLog[k] : b.lostLog[k] - b.lostLog[0];
                        n[k]++;
                    }
                }
            }
            System.out.printf(Locale.US, "  %-22s lost at %4.1f s; then stopped after %s, scanning after %s, found again %s, idle %s, moved while idle %.1f s%n",
                    gone > 100 ? "for good:" : "for " + (int) gone + " s, then back:", sum[0] / Math.max(1, n[0]),
                    n[1] == 0 ? "never" : String.format(Locale.US, "%.1f s", sum[1] / n[1]),
                    n[2] == 0 ? "never" : String.format(Locale.US, "%.1f s", sum[2] / n[2]),
                    n[3] == 0 ? "never" : String.format(Locale.US, "after %.1f s (%d of %d runs)", sum[3] / n[3], n[3], seeds),
                    n[4] == 0 ? "never" : String.format(Locale.US, "after %.1f s (%d of %d runs)", sum[4] / n[4], n[4], seeds), sum[5] / seeds);
        }
        System.out.printf(Locale.US, "(%.1f s)%n", (System.nanoTime() - start) / 1e9);
    }
}
