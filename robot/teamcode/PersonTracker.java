package org.firstinspires.ftc.teamcode;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;

import org.firstinspires.ftc.robotcore.internal.camera.calibration.CameraCalibration;
import org.firstinspires.ftc.vision.VisionProcessor; // this is how our code plugs into FTC's camera system
import org.opencv.calib3d.Calib3d;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfDouble;
import org.opencv.core.MatOfFloat;
import org.opencv.core.MatOfInt;
import org.opencv.core.MatOfByte;
import org.opencv.core.MatOfPoint;
import org.opencv.core.MatOfPoint2f;
import org.opencv.core.MatOfPoint3f;
import org.opencv.core.Point;
import org.opencv.core.Point3;
import org.opencv.core.Rect;                         // a box (x, y, width, height)
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.dnn.Dnn;
import org.opencv.dnn.Net;
import org.opencv.imgproc.Imgproc;                   // OpenCV's image tools
import org.opencv.objdetect.FaceDetectorYN;          // finds faces (YuNet)
import org.opencv.objdetect.FaceRecognizerSF;        // tells faces apart (SFace)
import org.opencv.video.Video;                       // for optical flow

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Finds the people in the webcam picture and follows the one you pick, same as the laptop app's BodyWatcher.
 * No calibration needed: put the yellow box on a person and press A.
 *
 * SEEING PEOPLE: the person detector (NanoDet-Plus, see PersonDetector below) runs on its own thread and keeps
 * looking at the newest picture as fast as it can. Everyone it finds gets a box. I match the boxes to the ones
 * from the last look by how much they overlap, and smooth them out. A box stays up for a moment after the detector
 * loses it so it doesn't flicker. Every new box gets checked once by the pose model (MediaPipe Pose, on a second
 * thread; the laptop uses YOLOX for this). Only boxes with a body in them count, so a wall or a coat isn't a person.
 *
 * FOLLOWING ONE: put the yellow box on them and press A. Their box gets updated every look, and in between looks
 * we follow points on them (Lucas-Kanade optical flow) to see how far they moved and how much closer they got.
 * We tell them apart from anyone else (like someone walking past) by how they look, using the OSNet re-ID model,
 * and that's also how we find them again anywhere in the picture if we lose them. Their clothes colours are a quick
 * check every other picture that nobody stepped in front of them. When WallE turns, every box moves with the picture.
 *
 * HOW FAR: from their pose (33 points on their body in 3D, plus OpenCV's solvePnP), and when their feet are in
 * view, from where their heels and toes touch the floor. The camera is CAMERA_HEIGHT_CM up and looks level.
 *
 * FTC calls processFrame() for every picture and onDrawFrame() to draw on the Driver Station camera view.
 */
public class PersonTracker implements VisionProcessor {

    // ===================== SETTINGS =====================

    /** The webcam is in WallE's left eye, this many cm left of the robot's centre line. */
    public static final double CAMERA_LEFT_OF_CENTER_CM = 10;

    /**
     * ZOOMED-IN LOOKS. The detector looks at a 416 x 416 picture, so the whole camera picture gets shrunk to fit (640 x
     * 480 to 416 x 312), and someone far away, or anyone with a wide-angle camera, ends up small. So every other look,
     * once someone's picked, it looks only at a square around them (ZOOM_BELOW: while they're less than this much of the
     * picture's height), where they're up to twice as big to the detector. Same work per look.
     */
    /**
     * A fisheye lens (many ultrawide webcams: straight lines bend, more towards the edges)? Then CAMERA_FOV_DEG is how
     * wide it sees, and points are straightened (straighten()) before any distance is worked out from them. On footage
     * from a 120-degree fisheye, without this distances were 35 to 40% off.
     */
    public static final boolean CAMERA_FISHEYE = false || Boolean.getBoolean("walle.fisheye"); // (true for a fisheye lens; the property: for tests on the Mac)
    public static final boolean ZOOM_LOOKS = !Boolean.getBoolean("walle.noZoom");
    private static final double ZOOM_BELOW = 0.6;
    private static final int MIN_ZOOM_PX = 208;

    /** How wide the webcam sees side to side, in degrees. A Logitech C270 is about 60, a C920 about 70. */
    public static final double CAMERA_FOV_DEG = Double.parseDouble(System.getProperty("walle.fovDeg", "70")); // (the property: for tests on the Mac)

    /** How high the webcam lens (WallE's left eye) is off the floor, in cm. It has to point straight ahead. */
    public static final double CAMERA_HEIGHT_CM = 73;

    /** Same as the laptop app: we keep a box this long after the detector stops seeing it (or two looks, if that's longer). */
    private static final long HOLD_NANOS = 600_000_000L;
    /** If someone overlaps a box from the last look by at least this much, we count them as the same person. */
    private static final double MATCH_OVERLAP = 0.3;
    /** How far a box jumps toward the newest look each time. It stays put for the rest, so it moves smoother. */
    private static final double SMOOTHING = 0.5;
    /** The detector has to find someone this many looks in a row before we check them (and show them). */
    private static final int CONFIRM_HITS = 2;
    /** If the pose model said a box wasn't a person, ask again after this long. They might have been half out of view. */
    private static final long RECHECK_NANOS = 2_000_000_000L;
    /** The lowest detector confidence (0..1) we take as a person. */
    private static final double MIN_SCORE = 0.25;
    /** A new box (someone we haven't got yet) needs the detector to be at least this sure. */
    private static final double NEW_PERSON_SCORE = 0.4;
    /** The pose model has to find a body in a new box this many times (in different looks) before it counts as a person. */
    private static final int BODY_CHECKS = 2; // (set low for dim or blurry pictures, since the pose model checks every new box anyway)

    /**
     * How alike someone has to look to be them (PersonDetector.samePerson, from the OSNet re-ID model): SAME_LOOK if
     * it could be them, SURE_LOOK to be sure. Once we've lost them, only the same person is locked back on to: their face,
     * anywhere in the picture; or, with no face in view, someone who looks like them at least FIND_AGAIN_LOOK, in
     * RELOCK_LOOKS looks in a row, and who doesn't look (or have a face) more like someone else WallE remembers. (On our
     * recordings, even with the light changing a lot, the real person was mostly 0.55 to 0.9 and someone else was mostly
     * around 0.5.)
     */
    private static final double SAME_LOOK = 0.55;
    private static final double SURE_LOOK = 0.68;
    private static final double FIND_AGAIN_LOOK = Double.parseDouble(System.getProperty("walle.findAgain", "0.65"));
    private static final int RELOCK_LOOKS = Integer.parseInt(System.getProperty("walle.relockLooks", "3"));
    /**
     * Checking every other picture that nobody stepped in front of them: their clothes colours (PersonDetector.clothes),
     * kept up to date with the light. Below this, someone else is in their box.
     */
    private static final double SAME_COLOURS = 0.5;
    /**
     * The detector can miss them for a while (dim light, blur). We hang on to them this long as long as we're still
     * following points on them (the forward-backward check makes sure the points didn't slide off them).
     * STILL_THEM_CLOTHES is only for telemetry: how well the colours in their box still match.
     */
    private static final long THEIR_HOLD_NANOS = 5_000_000_000L;
    private static final double STILL_THEM_CLOTHES = 0.45;
    /**
     * REMEMBERING PEOPLE (like the laptop app remembers faces): if someone matches a remembered person at least
     * RECOGNISE, it's them ("Person 3"). If they match nobody better than NEW_PERSON and we've seen them on their own
     * for NEW_PERSON_LOOKS looks, we remember them as someone new. It's saved on the Control Hub, so WallE still knows
     * them after you turn it off and on again.
     */
    private static final double RECOGNISE = 0.78;
    private static final double NEW_PERSON = 0.68;
    private static final double RECOGNISE_MARGIN = 0.04; // (and they must look more like that person than the next one by this)
    private static final int RECOGNISE_VOTES = 2;        // (two looks in a row have to agree)
    private static final int NEW_PERSON_LOOKS = 6;
    /**
     * FACES count for more than how someone looks (their clothes): a face stays the same when they change clothes, and
     * different people's faces are far less alike (tested on LFW, real photos shrunk to WallE's face sizes: the same
     * person about 0.6, different people about 0.1). If their face matches a remembered face at least FACE_RECOGNISE
     * (and better than anyone else's by FACE_MARGIN), it's them, whatever their body says. If it matches nobody's better
     * than FACE_NEW, they're someone new. Without a face in view, we go by their body, more strictly (above), and only
     * remember someone new by their body alone after NO_FACE_LOOKS looks.
     */
    private static final double FACE_RECOGNISE = 0.40;
    private static final double FACE_NEW = 0.30;
    private static final double FACE_MARGIN = 0.05;
    private static final int NO_FACE_LOOKS = 20;
    /** The file WallE remembers people in. It's in the robot app's own storage on the Control Hub. */
    public static final String MEMORY_FILE = "walle_people.bin";

    /** If someone steps in front of them, keep their last spot this long so they can come back out. */
    private static final long HIDDEN_NANOS = 3_000_000_000L;

    /** When we have both, the feet count for this much and the pose for the rest (feet are about twice as accurate). */
    private static final double FEET_WEIGHT = 0.8;
    /**
     * We measure distance to the front of their body, which is half an adult's chest depth in front of their hips
     * (the pose measures to the hips). Chest depth is about 24 cm, from ANSUR II, the US Army's 2012 survey of 6,068 adults.
     */
    private static final double BODY_HALF_DEPTH_CM = 12;
    /** Standing up, their toes (the closest of the pose's heel and toe points) are this far in front of their hips. */
    private static final double TOES_AHEAD_CM = 7;
    /** An adult's height in cm. Until we've measured their pose or feet, we use it for a first guess from how tall they look. */
    private static final double ADULT_HEIGHT_CM = 170;

    private static final boolean DEBUG = Boolean.getBoolean("walle.debug");

    /** FTC gives us the camera pictures in RGB (or RGBA). */
    private static final boolean CAMERA_GIVES_RGB = true;

    // ===================== WHAT THE OPMODE READS =====================

    /** Everything the OpMode needs to know about the person we're following, from the latest picture. */
    public static class Target {
        public final boolean seen;          // false = no one picked, or we lost them (then centerX and distanceCm are where we last saw them)
        public final double centerX;        // the middle of them, in camera pixels from the left
        public final double distanceCm;     // how far they are from the camera, to the front of their body
        public final int frameWidth;        // width of the camera picture
        /**
         * Where they'd be (pixels from the left) if they were straight ahead of the ROBOT'S centre. It's a bit right of
         * the middle because the camera is in the left eye. Steer toward this.
         */
        public final double straightAheadX;
        public final boolean known;         // someone has been picked (even if we've lost them right now)
        public final double match;          // how sure we are it's them (0..1, how alike they look)
        public final boolean person;        // always true (the OpMode still uses it)
        /**
         * Which way they went while they're lost: -1 = off the left side, 1 = off the right side, 0 = they should still
         * be in view (just hidden behind something or someone).
         */
        public final int exitSide;
        /**
         * The left and right of their box (camera pixels). Up close they fill most of the picture (WallE's eye is low and
         * the webcam's view narrow), and then their box says more than their middle or their distance does.
         */
        public final double boxLeft, boxRight;

        Target(boolean seen, double centerX, double distanceCm, int frameWidth, double straightAheadX,
               boolean known, double match, int exitSide) {
            this(seen, centerX, distanceCm, frameWidth, straightAheadX, known, match, exitSide, centerX, centerX);
        }

        public Target(boolean seen, double centerX, double distanceCm, int frameWidth, double straightAheadX,
                      boolean known, double match, int exitSide, double boxLeft, double boxRight) {
            this.boxLeft = boxLeft;
            this.boxRight = boxRight;
            this.seen = seen;
            this.centerX = centerX;
            this.distanceCm = distanceCm;
            this.frameWidth = frameWidth;
            this.straightAheadX = straightAheadX;
            this.known = known;
            this.match = match;
            this.person = true;
            this.exitSide = exitSide;
        }
    }

    // ===================== STATE =====================

    /** One person the detector keeps finding (in camera pixels). */
    private static final class Track {
        double x;
        double y;
        double width;
        double height;
        int hits = 1;
        long lastSeen;
        /** What the pose model said: null until we ask, then true (a person) or false (not a person). */
        Boolean confirmed;
        boolean checking;
        long nextCheck;
        float[] look;            // how they look (PersonDetector.describe)
        int bodyChecks;          // how many times the pose model has found a body in this box
        int checkedAtHits;       // (its look count when it was last checked: the next check waits for a new look)
        float[] colours;         // their clothes colours, kept up to date with the light (only for whoever we follow)
        int label;               // who they are in WallE's memory ("Person 3" = 3); 0 = we don't know yet
        boolean labelByFace;     // (we know who they are from their face, not just their body)
        float[] face;            // their face (PersonDetector.face), from the latest look, if it saw one
        long faceSeen;           // when (the look's time)
        long crossed;            // when their box last touched someone else's (that's when boxes can swap people)
        int doubts;              // (looks in a row their body didn't match their label: the box may be on someone else now)
        int voteFor;             // (body-only recognising: who the last looks said, and how many in a row)
        int votes;

        Rect rect() {
            return new Rect((int) Math.round(x), (int) Math.round(y), (int) Math.round(width), (int) Math.round(height));
        }
    }

    /** What one look found: everyone's box and how they look, plus the pose and feet of whoever's most likely them. */
    private static final class Look {
        final List<Rect> people;
        final List<float[]> looks;
        final List<Double> scores;     // how sure the detector was of each one
        final List<float[]> faces;     // each one's face (null if we didn't see it clearly)
        final int measured;        // which person got measured (-1 = nobody)
        final double poseCm;       // distance from their pose (to their hips), -1 if we don't know
        final double feetRow;      // the picture row their heels and toes are on (-1 = not in view)
        final double movedX;       // how far they'd moved (from the points) when this picture was taken
        final double movedY;
        final double grown;
        final Rect area;           // the part of the picture the detector looked at (null = all of it; see ZOOM_LOOKS)

        Look(List<Rect> people, List<float[]> looks, List<Double> scores, List<float[]> faces, int measured, double poseCm,
             double feetRow, double movedX, double movedY, double grown, Rect area) {
            this.area = area;
            this.people = people;
            this.looks = looks;
            this.scores = scores;
            this.faces = faces;
            this.measured = measured;
            this.poseCm = poseCm;
            this.feetRow = feetRow;
            this.movedX = movedX;
            this.movedY = movedY;
            this.grown = grown;
        }
    }

    private int frameWidth = 640;            // size of the camera picture
    private int frameHeight = 480;

    // Picking who to follow: one person is highlighted (yellow box), and the driver moves the highlight along.
    private Track highlighted;
    private volatile int highlightSteps;     // +1 = move the highlight one person right, -1 = left (from the OpMode)
    private volatile Rect highlightedBox;    // (for drawing)
    private volatile boolean showHighlight = true;
    private volatile boolean chooseRequested;
    private volatile boolean forgetRequested;
    private volatile String message = "";

    private final PersonDetector detector;   // only the detector's thread uses this one...
    private final PersonDetector checker;    // ...and only the checking thread uses this one
    private final List<Track> tracks = new ArrayList<>();
    private volatile List<Rect> shownPeople = new ArrayList<>(); // (just for drawing)

    // The detector's thread: the newest picture waiting for it, and the last look it finished.
    private final Object handoff = new Object();
    private Mat waiting;
    private boolean busy;
    private float[] wantedLook;           // (tells the detector's thread whose pose to measure)
    private Rect wantedNear;
    private volatile Look latestLook;
    private volatile long lookRound;
    private long usedRound;
    private long lastLookAt;                 // when the last look came in (nanoseconds)
    private long lookTook = 300_000_000L;    // how long a look usually takes (nanoseconds)

    // The checking thread.
    private final Object checkHandoff = new Object();
    private Mat checkFrame;
    private List<Track> checkTracks;
    private List<Rect> checkBoxes;
    private boolean checkBusy;
    private final java.util.concurrent.ConcurrentLinkedQueue<Object[]> answers = new java.util.concurrent.ConcurrentLinkedQueue<>();
    private volatile boolean closed;

    // The person we're following.
    private Track them;                      // their box (null = nobody picked, or we lost them)
    private Rect zoomNear;                   // where to zoom in for the detector's next look (null = don't; see ZOOM_LOOKS)
    private boolean pickedByFace;            // findThem's last pick was by their face (not just their body)
    private int relockVotes;                 // looks in a row that found them by their body while they were lost
    private boolean chosen;                  // someone has been picked
    private float[] theirLook;
    /** Their face, from a few sides (PersonDetector.face): it tells them apart from someone dressed the same. */
    private final List<float[]> theirFaces = new ArrayList<>();
    private Rect lastBox;                    // where we last saw them (camera pixels)
    private long hiddenSince;                // when someone stepped in front of them (0 = nobody has)
    private double lastDistanceCm = 150;
    private boolean measuredYet;
    private double poseFactor = 1;           // times their pose distance by this to get it right (they're bigger or smaller than average)
    private double sureWidth;                // how wide they were (pixels) the last time we were sure how far...
    private double sureWidthCm;              // ...away they were (from their pose or feet)
    private double lastCenterX = 320;
    private double moveX;                    // how fast they're moving across the picture (pixels per picture)
    private double guessX = 320;             // while they're lost: where we think they are now
    private int wentTo;
    private double alike = 1;

    // Points on them that we follow from picture to picture (optical flow, on a small grey copy of the picture).
    private static final int FLOW_WIDTH = 320;
    private final Mat flowGray = new Mat();
    private final Mat lastFlowGray = new Mat();
    private MatOfPoint2f flowPoints = new MatOfPoint2f();
    private double movedX;                   // how far they've moved sideways since we started (camera pixels)...
    private double movedY;
    private double grown = 1;                // ...and how much bigger they've gotten
    private double movedXAtLook;             // the same numbers, from when the picture the detector is looking at was taken
    private double movedYAtLook;
    private double grownAtLook = 1;
    private double lookMovedX;               // (for the look that's waiting)
    private double lookMovedY;
    private double lookGrown = 1;
    private Rect atLastLook;
    private Rect lastFoundBox;               // their box when a look last found them (not moved by the points since)
    private double foundMoveX;               // how far their box moved across the picture from one look to the next (pixels)                 // their box from the last look
    private boolean stillLooksLikeThem = true; // the clothes in their box still roughly match (we check every other picture)
    private int pictures;

    // How far the whole picture slid sideways since the last one (WallE turning). All the boxes move with it.
    private final Mat tiny = new Mat();
    private final Mat lastTiny = new Mat();
    private final Mat gray = new Mat();
    private double slide;

    private volatile Target latest = new Target(false, 320, 0, 640, 320, false, 0, 0);
    private volatile String lastError;

    // For drawing on the Driver Station (made the first time we need them).
    private Paint highlightPaint;
    private Paint boxPaint;
    private Paint peoplePaint;
    private Paint textPaint;

    private final PersonMemory memory;       // the people WallE remembers (null = none)
    private int theirLabel;                  // who we're following ("Person 3" = 3; 0 = don't know yet)
    private long lastSaved;
    /** The boxes of people we already know by their face (the detector thread checks their face less often). */
    private volatile List<Rect> faceKnown = new ArrayList<>();
    private volatile List<String> shownLabels = new ArrayList<>(); // (for drawing: each shown person's label)
    private volatile boolean forgetEveryoneRequested;

    /** For the real robot. @param context hardwareMap.appContext, used to unpack the model files the first time */
    public PersonTracker(Context context) {
        this(unpackPersonModels(context), new File(context.getFilesDir(), MEMORY_FILE).getAbsolutePath());
    }

    /** Takes the path to the person detector's model file (the pose model has to be in the same folder). Remembers nobody. */
    public PersonTracker(String personModelPath) {
        this(personModelPath, null);
    }

    /** @param memoryPath the file we remember people in (we read it now and write it as WallE meets people), or null */
    public PersonTracker(String personModelPath, String memoryPath) {
        memory = memoryPath == null ? null : new PersonMemory(new File(memoryPath));
        detector = new PersonDetector(personModelPath);
        checker = new PersonDetector(personModelPath);
        if (memory != null) {
            memory.setFacesWork(detector.facesWork());
        }
        startThread(this::runDetector, "person detector");
        startThread(this::runChecker, "person checker");
    }

    private static void startThread(Runnable body, String name) {
        Thread thread = new Thread(body, name);
        thread.setDaemon(true);
        thread.start();
    }

    // ===================== CONTROLS (called by the OpMode) =====================

    /** Start following whoever is highlighted. */
    public void choosePerson() {
        chooseRequested = true;
    }

    /** Move the highlight to the next person to the right (+1) or left (-1). It wraps round at the ends. */
    public void highlightNext(int direction) {
        highlightSteps += Integer.signum(direction);
    }

    /** Where the highlighted person is (camera pixels), or null if no one is in view. */
    public Rect getHighlighted() {
        return highlightedBox;
    }

    /** Stop following whoever we're following. */
    public void forgetPerson() {
        forgetRequested = true;
    }

    /** Show the highlight (yellow box) on the Driver Station, or not. */
    public void setHighlightVisible(boolean visible) {
        showHighlight = visible;
    }

    /** Where the person we're following is right now (camera pixels), or null. */
    public Rect getBox() {
        Track t = them;
        return t == null ? null : t.rect();
    }

    /** The label for each person in getPeople() ("Person 3"), or "" if we don't know them yet. */
    public List<String> getPeopleLabels() {
        return shownLabels;
    }

    /** How many people WallE remembers right now. */
    public int peopleRemembered() {
        return memory == null ? 0 : memory.size();
    }

    /** Make WallE forget everyone (and wipe the saved file too). */
    public void forgetEveryone() {
        forgetEveryoneRequested = true;
    }

    /** Who we're following ("Person 3"), or "" if nobody or we don't know them yet. */
    public String followedLabel() {
        return theirLabel > 0 ? "Person " + theirLabel : "";
    }

    /** Everyone the detector sees right now (camera pixels), already checked to be people. */
    public List<Rect> getPeople() {
        return shownPeople;
    }

    /** How many people are in view right now. */
    public int peopleInView() {
        return shownPeople.size();
    }

    public Target getTarget() {
        return latest;
    }

    /** What happened the last time you pressed A ("" if it worked). */
    public String getMessage() {
        return message;
    }

    /** The last error from the camera code (we show it on telemetry), or null if everything's fine. */
    public String getLastError() {
        return lastError;
    }

    /** Stops the detector threads. Call this when the OpMode ends. */
    public void close() {
        if (memory != null) {
            memory.save();
        }
        closed = true;
        synchronized (handoff) {
            handoff.notifyAll();
        }
        synchronized (checkHandoff) {
            checkHandoff.notifyAll();
        }
    }

    // ===================== CAMERA THREAD =====================

    @Override
    public void init(int width, int height, CameraCalibration calibration) {
        frameWidth = width;
        frameHeight = height;
    }

    @Override
    public Object processFrame(Mat frame, long captureTimeNanos) {
        long now = System.nanoTime();
        try {
            measureSlide(frame);
            for (Track t : tracks) {
                if (t != them) {
                    t.x += slide; // (WallE turned, so everyone moved across the picture with it)
                }
            }
            followPoints(frame);
            checkStillThem(frame, now);
            if (lastBox != null) {
                lastBox.x += (int) Math.round(slide);
            }
            guessX += slide;

            synchronized (handoff) { // hand the newest picture to the detector when it's free
                if (waiting == null && !busy) {
                    waiting = frame.clone();
                    wantedLook = theirLook == null ? null : theirLook.clone();
                    wantedNear = them != null ? them.rect() : lastBox;
                    zoomNear = them != null ? them.rect() : null; // (lost: whole-picture looks, they could be anywhere)
                    lookMovedX = movedX;
                    lookMovedY = movedY;
                    lookGrown = grown;
                    handoff.notifyAll();
                }
            }
            Look look = latestLook;
            if (lookRound != usedRound && look != null) {
                usedRound = lookRound;
                movedXAtLook = look.movedX;
                movedYAtLook = look.movedY;
                grownAtLook = look.grown;
                lookTook = lastLookAt == 0 ? lookTook : (long) (0.7 * lookTook + 0.3 * (now - lastLookAt));
                lastLookAt = now;
                use(look, now);
            }
            long hold = Math.max(HOLD_NANOS, (long) (2.5 * lookTook));
            // (Only while their box is well inside the picture: at the edge they've probably walked out of it, and the
            // points would just hang on to the background there.)
            boolean pointsOnThem = flowPoints.rows() >= 8 && them != null
                    && them.x > 0.03 * frameWidth && them.x + them.width < 0.97 * frameWidth;
            tracks.removeIf(t -> now - t.lastSeen > hold && !(t == them && hiddenSince > 0 && now - hiddenSince < HIDDEN_NANOS)
                    && !(t == them && pointsOnThem && now - t.lastSeen < THEIR_HOLD_NANOS));
            if (them != null && !tracks.contains(them)) {
                if (DEBUG) System.err.printf("LOST: last seen %.2f s ago, points %d, people %d, hidden %b%n", (now - them.lastSeen) / 1e9, flowPoints.rows(), tracks.size(), hiddenSince > 0);
                lose();
            }
            for (Object[] answer = answers.poll(); answer != null; answer = answers.poll()) {
                Track t = (Track) answer[0];
                t.checking = false;
                if ((Boolean) answer[1]) {
                    // (Once isn't enough: it has to find a body in the box again in another look.)
                    t.bodyChecks++;
                    t.confirmed = t.bodyChecks >= BODY_CHECKS ? Boolean.TRUE : null;
                } else {
                    t.bodyChecks = 0;
                    t.confirmed = Boolean.FALSE;
                    t.nextCheck = now + RECHECK_NANOS;
                }
            }
            askForChecks(frame, now);

            if (forgetRequested) {
                forgetRequested = false;
                forget();
            }
            if (forgetEveryoneRequested) {
                forgetEveryoneRequested = false;
                if (memory != null) {
                    memory.forgetAll();
                }
                for (Track t : tracks) {
                    t.label = 0;
                }
                theirLabel = 0;
            }
            recognise(now);
            if (chooseRequested) {
                chooseRequested = false;
                choose();
            }
            List<Rect> shown = new ArrayList<>();
            List<String> labels = new ArrayList<>();
            for (Track t : tracks) {
                if (Boolean.TRUE.equals(t.confirmed) && t.hits >= CONFIRM_HITS) {
                    shown.add(t.rect());
                    labels.add(t.label > 0 ? "Person " + t.label : "");
                }
            }
            shownPeople = shown;
            shownLabels = labels;
            moveHighlight();
            lastError = null;
        } catch (RuntimeException e) {
            lastError = String.valueOf(e.getMessage());
        }
        latest = makeTarget();
        return null;
    }

    /** A new look came in: match its people to our boxes (and to them), and work out how far away they are. */
    private void use(Look look, long now) {
        Set<Track> matched = new HashSet<>();
        Track before = them;
        int theirs = -1;
        if (them != null || (chosen && theirLook != null)) {
            theirs = findThem(look);
            // Lost (or hidden): their face locks back on at once; their body only in RELOCK_LOOKS looks in a row, so one
            // look of a stranger who happens to look like them doesn't.
            boolean lostOrHidden = them == null || hiddenSince > 0;
            if (lostOrHidden && theirs >= 0 && !pickedByFace) {
                relockVotes++;
                if (relockVotes < RELOCK_LOOKS) {
                    theirs = -1;
                }
            } else {
                relockVotes = 0;
            }
        }
        for (int i = 0; i < look.people.size(); i++) {
            Rect p = look.people.get(i);
            double since = 1;
            if (i == theirs && them != null) {
                // The look was of a picture from a moment ago, so they've moved since. Their points tell us how far.
                since = Math.max(0.8, Math.min(1.25, grown / grownAtLook));
                double cx = p.x + p.width / 2.0 + movedX - movedXAtLook;
                double cy = p.y + p.height / 2.0 + movedY - movedYAtLook;
                p = new Rect((int) Math.round(cx - p.width * since / 2), (int) Math.round(cy - p.height * since / 2),
                        (int) Math.round(p.width * since), (int) Math.round(p.height * since));
            }
            Track best = null;
            if (i == theirs && them != null) {
                best = them;
            } else {
                // (Never put someone else on their box. If we didn't find them, whoever overlaps it is in front of them.)
                double bestOverlap = MATCH_OVERLAP;
                for (Track t : tracks) {
                    double overlap = PersonDetector.overlap(p, t.rect());
                    if (!matched.contains(t) && t != them && overlap > bestOverlap) {
                        best = t;
                        bestOverlap = overlap;
                    }
                }
            }
            if ((best == null || matched.contains(best)) && i != theirs
                    && (i < look.scores.size() ? look.scores.get(i) : 1) < NEW_PERSON_SCORE) {
                continue; // (a faint find can keep someone we already have, but not start a new box: walls and coats)
            }
            if (best == null || matched.contains(best)) {
                best = new Track();
                best.x = p.x;
                best.y = p.y;
                best.width = p.width;
                best.height = p.height;
                tracks.add(best);
            } else {
                // (Their box moves all the way, since that's what we steer to. Everyone else gets smoothed, like on the laptop.)
                double k = best == them ? 0.8 : SMOOTHING;
                best.x += (p.x - best.x) * k;
                best.y += (p.y - best.y) * k;
                best.width += (p.width - best.width) * k;
                best.height += (p.height - best.height) * k;
                best.hits++;
            }
            best.lastSeen = now;
            float[] c = i < look.looks.size() ? look.looks.get(i) : null;
            if (c != null) {
                best.look = c;
            }
            float[] f = i < look.faces.size() ? look.faces.get(i) : null;
            if (f != null) {
                best.face = f;
                best.faceSeen = now;
            }
            matched.add(best);
            if (i == theirs) {
                if (them == null) { // found them again
                    best.confirmed = Boolean.TRUE;
                    best.hits = Math.max(best.hits, CONFIRM_HITS);
                }
                them = best;
                hiddenSince = 0;
                atLastLook = best.rect();
                // (Where a look last really saw them, and which way they were going: for which side they left on.)
                double foundAt = p.x + p.width / 2.0;
                if (lastFoundBox != null) {
                    foundMoveX = 0.6 * foundMoveX + 0.4 * (foundAt - (lastFoundBox.x + lastFoundBox.width / 2.0));
                }
                lastFoundBox = p.clone();
                learnLook(look, i);
                if (i == look.measured) {
                    // (Measured in that picture, so they're closer now by however much bigger they've gotten since.)
                    measure(p, look.poseCm > 0 ? look.poseCm / since : -1, look.feetRow, since);
                }
                flowPoints = new MatOfPoint2f(); // (new points on their new box)
            }
        }
        // If something was found once and not seen again, drop it right away (same as the laptop).
        // (Only if the look could have seen it: a zoomed-in look only sees part of the picture.)
        tracks.removeIf(t -> !matched.contains(t) && t.hits < CONFIRM_HITS && t != them
                && (look.area == null || look.area.contains(new Point(t.x + t.width / 2, t.y + t.height / 2))));
        if (them != null && them == before && !matched.contains(them)) {
            // Didn't find them this look. If someone else is where they were, that person is in front of them, so hold on.
            for (Track t : tracks) {
                if (t != them && matched.contains(t) && PersonDetector.overlap(t.rect(), them.rect()) > 0.3) {
                    if (hiddenSince == 0) {
                        hiddenSince = now;
                    }
                }
            }
        }
    }

    /**
     * Who's who, like the laptop app does with faces. Everyone in view gets matched to the people WallE remembers (by
     * how they look) and labelled with their number. If someone new is seen on their own for a few looks, we remember
     * them. Each remembered person keeps a few looks (front, back, side) as they turn around.
     */
    private void recognise(long now) {
        if (memory == null) {
            return;
        }
        Set<Integer> inUse = new HashSet<>();
        for (Track t : tracks) {
            if (t.label > 0) {
                inUse.add(t.label);
            }
        }
        for (Track t : tracks) {
            if (!Boolean.TRUE.equals(t.confirmed) || t.hits < CONFIRM_HITS || t.look == null || now - t.lastSeen > 0) {
                continue; // (only people the latest look found, and who've been checked to be people)
            }
            boolean alone = true;
            for (Track other : tracks) {
                alone &= other == t || PersonDetector.overlap(other.rect(), t.rect()) < 0.05;
            }
            if (!alone) {
                t.crossed = now;
            }
            float[] face = t.faceSeen == now ? t.face : null;
            if (face != null && alone) {
                // Their face decides who they are.
                double[] f = memory.bestFace(face);
                int number = (int) f[0];
                if (number > 0 && f[1] >= FACE_RECOGNISE && f[1] - f[2] >= FACE_MARGIN) {
                    if (t.label != number) {
                        for (Track other : tracks) {
                            if (other != t && other.label == number) {
                                other.label = 0; // (someone else had their number by their body: that was wrong)
                                other.labelByFace = false;
                            }
                        }
                        if (t == them) {
                            theirLabel = number;
                        }
                    }
                    t.label = number;
                    t.labelByFace = true;
                    inUse.add(number);
                    memory.learnFace(number, face);
                    memory.learn(number, t.look); // (their face says it's them, so this is how they look today)
                } else if (f[1] < FACE_NEW) {
                    // A face we don't know. If we only knew them by their body and that person has no face yet, it's
                    // their face. Otherwise they're someone new.
                    if (t.label > 0 && !t.labelByFace && !memory.hasFace(t.label)) {
                        memory.learnFace(t.label, face);
                        t.labelByFace = true;
                    } else {
                        t.label = memory.remember(t.look, face);
                        t.labelByFace = true;
                        if (t == them) {
                            theirLabel = t.label;
                        }
                        memory.save(); // (straight away: if WallE is switched off a moment later, they're still remembered)
                    }
                    inUse.add(t.label);
                }
            } else if (t.label > 0) {
                // Still them? When two people cross, a box can end up on the other one, and its label with it. If, since
                // they crossed someone, their body hasn't matched their label for two looks (and we haven't just seen
                // their face), drop the label. (Not otherwise: someone who turns round can look quite different from behind.)
                double own = memory.likeness(t.label, t.look);
                boolean faceLately = t.labelByFace && now - t.faceSeen < 2_000_000_000L;
                boolean justCrossed = now - t.crossed < 3_000_000_000L;
                t.doubts = own < NEW_PERSON && !faceLately && justCrossed ? t.doubts + 1 : 0;
                if (t.doubts >= 2) {
                    t.label = 0;
                    t.labelByFace = false;
                    t.doubts = 0;
                    t.votes = 0;
                    continue;
                }
                if (alone && t.hits % 10 == 0 && (faceLately || own >= RECOGNISE)) {
                    memory.learn(t.label, t.look); // (adds a new view of them, if it is one, when we're sure it's them)
                }
            } else {
                // No face in view: by their body, strictly (people's clothes can look a lot alike).
                double[] best = memory.best(t.look);
                int number = (int) best[0];
                if (number > 0 && best[1] >= RECOGNISE && best[1] - best[2] >= RECOGNISE_MARGIN && !inUse.contains(number)) {
                    t.votes = t.voteFor == number ? t.votes + 1 : 1;
                    t.voteFor = number;
                    if (t.votes >= RECOGNISE_VOTES) {
                        t.label = number;
                        inUse.add(number);
                    }
                } else if (alone && best[1] < NEW_PERSON && t.hits >= (memory.facesWork() ? NO_FACE_LOOKS : NEW_PERSON_LOOKS)) {
                    t.label = memory.remember(t.look, null);
                    inUse.add(t.label);
                    memory.save();
                } else {
                    t.votes = 0;
                }
            }
            if (t == them && theirLabel == 0) {
                theirLabel = t.label;
            }
        }
        List<Rect> known = new ArrayList<>();
        for (Track t : tracks) {
            if (t.labelByFace && now - t.faceSeen < 3_000_000_000L) {
                known.add(t.rect());
            }
        }
        faceKnown = known;
        if (them != null && them.label == 0 && theirLabel > 0 && them.look != null
                && (now - them.crossed > 3_000_000_000L || memory.likeness(theirLabel, them.look) >= NEW_PERSON)) {
            them.label = theirLabel; // (we found them again, so it's still them)
        }
        if (now - lastSaved > 5_000_000_000L) {
            lastSaved = now;
            memory.save();
        }
    }

    /**
     * Picks which person in the look is them: they look like them, they're about the same size, and close to where they
     * were. If they look like them for sure, they can be anywhere in the picture. Returns -1 if nobody fits.
     */
    private int findThem(Look look) {
        Rect near = them != null ? them.rect() : lastBox;
        boolean lostOrHidden = them == null || hiddenSince > 0;
        int best = -1;
        double bestScore = Double.NEGATIVE_INFINITY;
        pickedByFace = false;
        for (int i = 0; i < look.people.size(); i++) {
            Rect p = look.people.get(i);
            float[] c = i < look.looks.size() ? look.looks.get(i) : null;
            double same = PersonDetector.samePerson(theirLook, c);
            double face = theirFace(i < look.faces.size() ? look.faces.get(i) : null);
            if (face >= 0 && face < FACE_NEW) {
                continue; // (their face isn't theirs: it's someone else, however alike their clothes are)
            }
            boolean theirFace = face >= FACE_RECOGNISE; // (it's them, wherever they are)
            if (lostOrHidden && !onlyLikeThem(i < look.faces.size() ? look.faces.get(i) : null, c)) {
                continue; // (lost: never lock on to someone who's more like another person WallE knows)
            }
            double overlap = near == null ? 0 : PersonDetector.overlap(p, near);
            double away = near == null ? 0 : Math.abs(p.x + p.width / 2.0 - (near.x + near.width / 2.0)) / Math.max(p.width, near.width);
            double bigger = near == null ? 1 : Math.max((double) p.height / near.height, (double) p.width / near.width);
            boolean sized = (bigger > 0.4 && bigger < 2.5) || (them == null && same >= SURE_LOOK); // (if we lost them, WallE might have gotten a lot closer)
            boolean placed = them != null && hiddenSince == 0 ? (overlap > 0.1 || away < 1.0 || same >= SURE_LOOK)
                    : same >= FIND_AGAIN_LOOK; // (lost or hidden: anywhere, as long as they look like them)
            // (If they don't look like them, it's someone else. Except when they're the only one, right where they were, and
            // only a bit off.)
            boolean dressed = same < 0 || same >= SAME_LOOK || (them != null && look.people.size() == 1 && overlap > 0.4 && same >= 0.45);
            if (DEBUG && (them == null || hiddenSince > 0)) System.err.printf("  find again? looks %.2f size x%.2f away %.1f -> %b%n", same, bigger, away, sized && placed && dressed);
            if (theirFace || (sized && placed && dressed)) {
                double score = (same < 0 ? 0.7 : same) + 0.5 * overlap - 0.2 * Math.min(3, away) + (theirFace ? 1 : 0);
                if (score > bestScore) {
                    bestScore = score;
                    best = i;
                    pickedByFace = theirFace;
                }
            }
        }
        return best;
    }

    /**
     * False if this person's face is someone else's that WallE remembers, or (when we know who they are) their body is
     * clearly more like someone else's than like theirs.
     */
    private boolean onlyLikeThem(float[] face, float[] look) {
        if (memory == null) {
            return true;
        }
        if (face != null) {
            double[] f = memory.bestFace(face);
            if (f[0] > 0 && f[0] != theirLabel && f[1] >= FACE_RECOGNISE && theirFace(face) < f[1] - FACE_MARGIN) {
                return false;
            }
        }
        if (look != null && theirLabel > 0) {
            double[] b = memory.best(look);
            if (b[0] > 0 && b[0] != theirLabel && b[1] >= RECOGNISE && memory.likeness(theirLabel, look) < b[1] - RECOGNISE_MARGIN) {
                return false;
            }
        }
        return true;
    }

    /** How alike this face is to theirs (the best of their faces we have), or -1 if there's no face to compare. */
    private double theirFace(float[] face) {
        double best = -1;
        for (float[] f : theirFaces) {
            best = Math.max(best, PersonDetector.sameFace(f, face));
        }
        return best;
    }

    /** Keep learning how they look as they turn and the light changes, but only when we're sure it's them and nobody overlaps. */
    private void learnLook(Look look, int i) {
        float[] c = i < look.looks.size() ? look.looks.get(i) : null;
        if (c == null) {
            return;
        }
        Rect p = look.people.get(i);
        for (int k = 0; k < look.people.size(); k++) {
            if (k != i && PersonDetector.overlap(look.people.get(k), p) > 0.05) {
                return;
            }
        }
        float[] face = i < look.faces.size() ? look.faces.get(i) : null;
        double faceSame = theirFace(face);
        if (face != null && theirFaces.size() < 6 && (theirFaces.isEmpty() ? PersonDetector.samePerson(theirLook, c) >= SURE_LOOK
                : faceSame >= FACE_RECOGNISE && faceSame < 0.8)) {
            theirFaces.add(face.clone()); // (a new view of their face)
        }
        double same = PersonDetector.samePerson(theirLook, c);
        alike = same < 0 ? 1 : same;
        if (theirLook == null) {
            theirLook = c.clone();
        } else if (same >= SURE_LOOK) {
            PersonDetector.blend(theirLook, c, 0.1f);
        }
    }

    /**
     * Keeps one person highlighted: whoever the driver moved it to, or else whoever is nearest the middle of the
     * picture (or the person we're following). LB/RB (highlightNext) moves it to the next person left or right.
     */
    private void moveHighlight() {
        List<Track> shown = new ArrayList<>();
        for (Track t : tracks) {
            if (Boolean.TRUE.equals(t.confirmed) && t.hits >= CONFIRM_HITS) {
                shown.add(t);
            }
        }
        Collections.sort(shown, (p, q) -> Double.compare(p.x + p.width / 2, q.x + q.width / 2)); // left to right
        if (highlighted == null || !shown.contains(highlighted)) {
            // (Whoever we're following; if no one, whoever is nearest the middle of the picture.)
            highlighted = them != null && shown.contains(them) ? them : null;
            if (highlighted == null) {
                double nearest = Double.MAX_VALUE;
                for (Track t : shown) {
                    double off = Math.abs(t.x + t.width / 2 - frameWidth / 2.0);
                    if (off < nearest) {
                        nearest = off;
                        highlighted = t;
                    }
                }
            }
        }
        int steps = highlightSteps;
        highlightSteps -= steps;
        if (steps != 0 && !shown.isEmpty()) {
            int i = Math.max(0, shown.indexOf(highlighted));
            i = Math.floorMod(i + steps, shown.size());
            highlighted = shown.get(i);
        }
        highlightedBox = highlighted == null ? null : highlighted.rect();
    }

    /** Follow whoever is highlighted. */
    private void choose() {
        Track best = highlighted;
        if (best == null || !tracks.contains(best)) {
            message = "No one in view yet";
            return;
        }
        forget();
        them = best;
        chosen = true;
        theirLook = best.look == null ? null : best.look.clone();
        theirLabel = best.label;
        if (memory != null && best.labelByFace) {
            theirFaces.addAll(memory.facesOf(best.label)); // (we already know their face)
        }
        if (best.face != null && theirFaces.isEmpty()) {
            theirFaces.add(best.face.clone());
        }
        lastBox = best.rect();
        // First guess from how tall they look (assuming an adult), until we've measured their pose or feet.
        boolean cut = best.y <= 0.02 * frameHeight || best.y + best.height >= 0.98 * frameHeight;
        lastDistanceCm = cut ? 120 : Math.max(50, focal() * ADULT_HEIGHT_CM / Math.max(1, best.height) - BODY_HALF_DEPTH_CM);
        message = "";
    }

    private void forget() {
        them = null;
        relockVotes = 0;
        lastFoundBox = null;
        foundMoveX = 0;
        theirLabel = 0;
        chosen = false;
        theirLook = null;
        theirFaces.clear();
        lastBox = null;
        hiddenSince = 0;
        measuredYet = false;
        poseFactor = 1;
        sureWidth = 0;
        alike = 1;
        wentTo = 0;
    }

    private void lose() {
        if (them != null) {
            lastBox = them.rect();
        }
        them = null;
        hiddenSince = 0;
        // Which side did they go? Judged from where a look last really saw them (the box the points held on to since can
        // be stuck on the background): touching the left or right edge of the picture, or near one and heading for it.
        Rect b = lastFoundBox != null ? lastFoundBox : lastBox;
        double at = b == null ? lastCenterX : b.x + b.width / 2.0;
        boolean leftEdge = b != null && b.x <= 0.03 * frameWidth;
        boolean rightEdge = b != null && b.x + b.width >= 0.97 * frameWidth;
        double headingTo = at + 2 * foundMoveX;
        if (leftEdge != rightEdge) {
            wentTo = leftEdge ? -1 : 1;
        } else if (leftEdge) {
            wentTo = 0; // (touching both sides: right in front of WallE)
        } else {
            wentTo = headingTo < 0.1 * frameWidth || (at < 0.3 * frameWidth && foundMoveX < -0.02 * frameWidth) ? -1
                    : headingTo > 0.9 * frameWidth || (at > 0.7 * frameWidth && foundMoveX > 0.02 * frameWidth) ? 1 : 0;
        }
        guessX = at;
    }

    // ===================== HOW FAR =====================

    /**
     * Works out their distance (cm, to the front of their body) from this look. We use their feet when they're in view
     * (where they touch the floor, which only needs the camera height), or their pose (corrected for how big they are,
     * learnt from their feet). Up close with neither, we use how much wider they've gotten since we were last sure.
     */
    private void measure(Rect now, double poseCm, double feetRow, double since) {
        double feetCm = feetRow > 0 ? floorDistance(feetRow) / since : -1;
        // The pose model sometimes guesses feet that are really out of view. We only trust the feet if the pose roughly
        // agrees (or, with no pose, if the feet are well inside the picture).
        if (feetCm > 0 && (poseCm > 0 ? Math.abs(Math.log((feetCm + TOES_AHEAD_CM) / (poseCm * poseFactor))) > Math.log(1.2)
                : feetRow > 0.94 * frameHeight)) {
            feetCm = -1;
        }
        if (poseCm > 0 && feetCm > 0) {
            // Comparing the pose distance (to their hips) with the floor tells us how much bigger or smaller than an average
            // body they are. We learn it bit by bit, and it fixes their pose distance when their feet are out of view.
            double ratio = (feetCm + TOES_AHEAD_CM) / poseCm;
            poseFactor = Math.max(0.8, Math.min(1.25, Math.exp(0.7 * Math.log(poseFactor) + 0.3 * Math.log(ratio))));
        }
        double byFeet = feetCm > 0 ? feetCm + TOES_AHEAD_CM - BODY_HALF_DEPTH_CM : -1;
        double byPose = poseCm > 0 ? poseCm * poseFactor - BODY_HALF_DEPTH_CM : -1;
        boolean onlyMiddle = now.y <= 0.02 * frameHeight && now.y + now.height >= 0.98 * frameHeight;
        boolean sidesInView = now.x > 0.04 * frameWidth && now.x + now.width < 0.96 * frameWidth;
        double cm = -1;
        double keep = measuredYet ? 0.15 : 0; // (keep a bit of the last distance so it's steadier, but doesn't lag behind)
        if (byFeet > 0 && byPose > 0) {
            cm = FEET_WEIGHT * byFeet + (1 - FEET_WEIGHT) * byPose;
        } else if (byFeet > 0 || byPose > 0) {
            cm = byFeet > 0 ? byFeet : byPose;
            if (onlyMiddle && measuredYet) {
                keep = 0.5; // (head and feet are out of the picture, so the pose is only a rough guess)
            }
        } else if (sureWidth > 0 && sidesInView && now.width > sureWidth && now.y <= 0.03 * frameHeight) {
            cm = sureWidthCm * sureWidth / now.width; // wider than when we were last sure means that much closer
            keep = 0.3;
        }
        if (cm > 0) {
            if (sidesInView && (byFeet > 0 || !onlyMiddle) && (byFeet > 0 || byPose > 0)) {
                sureWidth = now.width;
                sureWidthCm = cm;
            }
            double most = 40 + 0.3 * lastDistanceCm; // (the gap between a person and WallE can only change so fast)
            cm = measuredYet ? Math.max(lastDistanceCm - most, Math.min(lastDistanceCm + most, cm)) : cm;
            if (KALMAN) {
                double sure = byFeet > 0 ? 0.04 : byPose > 0 ? (onlyMiddle ? 0.2 : 0.08) : 0.15; // (how far off it may be)
                lastDistanceCm = Math.max(20, filterDistance(cm, sure * cm));
            } else {
                lastDistanceCm = Math.max(20, keep * lastDistanceCm + (1 - keep) * cm);
            }
            measuredYet = true;
        }
        double floorAtBottom = floorDistance(straighten(frameWidth / 2.0, frameHeight, frameWidth, frameHeight).y);
        if (now.y + now.height >= 0.98 * frameHeight && byFeet <= 0 && floorAtBottom > 0) {
            // (Feet are off the bottom of the picture, so they're closer than the floor there.)
            lastDistanceCm = Math.min(lastDistanceCm, floorAtBottom + TOES_AHEAD_CM - BODY_HALF_DEPTH_CM);
        }
    }

    /**
     * OpenCV's Kalman filter on their distance: it keeps how far they are and how fast that's changing, and weighs each
     * new measurement by how much it can be trusted (feet: a few %, pose: more, only their middle in view: a lot).
     */
    private double filterDistance(double cm, double offBy) {
        long now = System.nanoTime();
        if (distanceFilter == null || !measuredYet) {
            distanceFilter = new org.opencv.video.KalmanFilter(2, 1, 0, CvType.CV_64F);
            Mat h = new Mat(1, 2, CvType.CV_64F);
            h.put(0, 0, 1, 0);
            distanceFilter.set_measurementMatrix(h);
            Mat state = new Mat(2, 1, CvType.CV_64F);
            state.put(0, 0, cm, 0);
            distanceFilter.set_statePost(state);
            Mat p = Mat.zeros(2, 2, CvType.CV_64F);
            p.put(0, 0, offBy * offBy, 0, 0, 100 * 100);
            distanceFilter.set_errorCovPost(p);
            filterAt = now;
            return cm;
        }
        double dt = Math.max(0.01, Math.min(1, (now - filterAt) / 1e9));
        filterAt = now;
        Mat a = new Mat(2, 2, CvType.CV_64F);
        a.put(0, 0, 1, dt, 0, 1);
        distanceFilter.set_transitionMatrix(a);
        double q = KALMAN_ACCEL * KALMAN_ACCEL; // (how fast the gap's speed can change: people and WallE speed up and stop)
        Mat qm = new Mat(2, 2, CvType.CV_64F);
        qm.put(0, 0, q * dt * dt * dt * dt / 4, q * dt * dt * dt / 2, q * dt * dt * dt / 2, q * dt * dt);
        distanceFilter.set_processNoiseCov(qm);
        Mat state = distanceFilter.get_statePost();
        state.put(0, 0, lastDistanceCm); // (the points may have moved it on since the last look)
        distanceFilter.set_statePost(state);
        distanceFilter.predict();
        Mat r = new Mat(1, 1, CvType.CV_64F);
        r.put(0, 0, offBy * offBy);
        distanceFilter.set_measurementNoiseCov(r);
        Mat z = new Mat(1, 1, CvType.CV_64F);
        z.put(0, 0, cm);
        return distanceFilter.correct(z).get(0, 0)[0];
    }

    private org.opencv.video.KalmanFilter distanceFilter;
    private long filterAt;
    /** Use OpenCV's Kalman filter for their distance (see filterDistance), and how fast the gap's speed can change (cm/s/s). */
    static final boolean KALMAN = !"false".equals(System.getProperty("walle.kalman")); // (on recordings: distance 10.4% off before, 9.9% with it)
    static final double KALMAN_ACCEL = Double.parseDouble(System.getProperty("walle.kalmanAccel", "150"));

    /** How far away the floor is (cm) at this row of the picture, since the camera looks straight ahead. -1 if we can't tell. */
    private double floorDistance(double row) {
        double below = Math.atan((row - frameHeight / 2.0) / focal());
        return below < Math.toRadians(4) ? -1 : CAMERA_HEIGHT_CM / Math.tan(below);
    }

    /** The camera's focal length, in camera pixels. */
    private double focal() {
        return lensFocal(frameWidth);
    }

    /** The focal length (pixels) for a picture this wide: for a fisheye lens, of the straightened picture (straighten()). */
    static double lensFocal(int width) {
        return CAMERA_FISHEYE ? (width / 2.0) / (Math.toRadians(CAMERA_FOV_DEG) / 2)
                : (width / 2.0) / Math.tan(Math.toRadians(CAMERA_FOV_DEG) / 2);
    }

    /**
     * Where a point of the camera picture would be if the lens didn't bend straight lines (with a fisheye lens; any other,
     * it's where it is). A fisheye lens puts a point at an angle t from straight ahead f * t from the middle, where a
     * normal lens puts it f * tan(t): so the distance maths (where their feet are, their pose) needs it straightened.
     */
    static Point straighten(double x, double y, int width, int height) {
        if (!CAMERA_FISHEYE) {
            return new Point(x, y);
        }
        double f = lensFocal(width), dx = x - width / 2.0, dy = y - height / 2.0, r = Math.hypot(dx, dy);
        double k = r < 1e-6 ? 1 : f * Math.tan(Math.min(1.4, r / f)) / r;
        return new Point(width / 2.0 + dx * k, height / 2.0 + dy * k);
    }

    // ===================== THE RESULT =====================

    private Target makeTarget() {
        Track t = them;
        if (t != null) {
            Rect r = t.rect();
            double centerX = r.x + r.width / 2.0;
            moveX = latest.seen ? 0.7 * moveX + 0.3 * (centerX - lastCenterX) : 0;
            lastCenterX = centerX;
            lastBox = r;
        }
        // Something dead ahead of the robot's centre shows up this far right of the middle (because the camera is in the left eye).
        double ahead = frameWidth / 2.0 + focal() * CAMERA_LEFT_OF_CENTER_CM / Math.max(lastDistanceCm, 10);
        int exit = 0;
        if (t == null && chosen) {
            // Lost: which way they went, so WallE turns that way. Once our guess says they're back near the middle of the
            // picture it goes to 0 (stop turning, or WallE swings right past them).
            exit = wentTo != 0 && (guessX < 0.25 * frameWidth || guessX > 0.75 * frameWidth) ? wentTo : 0;
            if (wentTo != 0 && exit == 0 && (guessX < 0 || guessX > frameWidth)) {
                exit = wentTo;
            }
        }
        Rect b = lastBox != null ? lastBox : new Rect((int) lastCenterX, 0, 0, 0);
        return new Target(t != null, lastCenterX, lastDistanceCm, frameWidth, ahead, chosen, t != null ? alike : 0, exit,
                Math.max(0, b.x), Math.min(frameWidth, b.x + b.width));
    }

    /**
     * Between looks we follow points on them from the last picture to this one. The points are corners (Shi and Tomasi's
     * "Good Features to Track") and we follow them with Lucas-Kanade optical flow. How far they moved moves the box, and
     * how much they spread apart tells us how much closer they got. We skip this while someone's in front of them (the
     * points would follow that person instead).
     */
    private void followPoints(Mat frame) {
        double k = (double) FLOW_WIDTH / frameWidth;
        Imgproc.resize(frame, flowGray, new Size(FLOW_WIDTH, Math.round(frameHeight * k)), 0, 0, Imgproc.INTER_AREA);
        Imgproc.cvtColor(flowGray, flowGray, frame.channels() == 4 ? Imgproc.COLOR_RGBA2GRAY : Imgproc.COLOR_RGB2GRAY);
        Track t = them;
        try {
            if (t == null || hiddenSince > 0 || lastFlowGray.empty()) {
                flowPoints = new MatOfPoint2f();
                return;
            }
            if (flowPoints.rows() >= 6) {
                MatOfPoint2f next = new MatOfPoint2f();
                MatOfByte ok = new MatOfByte();
                MatOfFloat err = new MatOfFloat();
                Video.calcOpticalFlowPyrLK(lastFlowGray, flowGray, flowPoints, next, ok, err);
                // Forward-backward check (Kalal, Mikolajczyk and Matas, 2010): follow each point backwards too. We only keep points
                // that come back to where they started, because those were really followed (not lost in blur or noise).
                MatOfPoint2f back = new MatOfPoint2f();
                MatOfByte okBack = new MatOfByte();
                Video.calcOpticalFlowPyrLK(flowGray, lastFlowGray, next, back, okBack, err);
                Point[] a = flowPoints.toArray();
                Point[] b = next.toArray();
                Point[] c = back.toArray();
                byte[] good = ok.toArray();
                byte[] goodBack = okBack.toArray();
                List<Point> from = new ArrayList<>();
                List<Point> to = new ArrayList<>();
                for (int i = 0; i < a.length; i++) {
                    if (good[i] != 0 && goodBack[i] != 0 && Math.hypot(c[i].x - a[i].x, c[i].y - a[i].y) < 1.0) {
                        from.add(a[i]);
                        to.add(b[i]);
                    }
                }
                back.release();
                if (from.size() >= 6) {
                    double[] dx = new double[from.size()];
                    double[] dy = new double[from.size()];
                    for (int i = 0; i < dx.length; i++) {
                        dx[i] = to.get(i).x - from.get(i).x;
                        dy[i] = to.get(i).y - from.get(i).y;
                    }
                    double mx = median(dx) / k;
                    double my = median(dy) / k;
                    // How much they spread apart: each point's distance from the middle now, compared to before.
                    Point c0 = middle(from);
                    Point c1 = middle(to);
                    List<Double> ratios = new ArrayList<>();
                    for (int i = 0; i < from.size(); i++) {
                        double d0 = Math.hypot(from.get(i).x - c0.x, from.get(i).y - c0.y);
                        double d1 = Math.hypot(to.get(i).x - c1.x, to.get(i).y - c1.y);
                        if (d0 > 4) {
                            ratios.add(d1 / d0);
                        }
                    }
                    double grew = 1;
                    if (ratios.size() >= 5) {
                        double[] r = new double[ratios.size()];
                        for (int i = 0; i < r.length; i++) {
                            r[i] = ratios.get(i);
                        }
                        grew = Math.max(0.93, Math.min(1.07, median(r)));
                    }
                    double cx = t.x + t.width / 2 + mx;
                    double cy = t.y + t.height / 2 + my;
                    t.width *= grew;
                    t.height *= grew;
                    t.x = cx - t.width / 2;
                    t.y = cy - t.height / 2;
                    movedX += mx;
                    movedY += my;
                    grown *= grew;
                    lastDistanceCm /= grew;
                    flowPoints = new MatOfPoint2f(to.toArray(new Point[0]));
                } else {
                    flowPoints = new MatOfPoint2f();
                }
            }
            if (flowPoints.rows() < 12) { // (new points on the middle of them, not the background around them)
                Rect inner = intersect(new Rect((int) ((t.x + 0.2 * t.width) * k), (int) ((t.y + 0.1 * t.height) * k),
                        (int) (0.6 * t.width * k), (int) (0.8 * t.height * k)), new Rect(0, 0, flowGray.cols(), flowGray.rows()));
                if (inner.width >= 8 && inner.height >= 8) {
                    Mat mask = Mat.zeros(flowGray.size(), CvType.CV_8UC1);
                    mask.submat(inner).setTo(new Scalar(255));
                    MatOfPoint corners = new MatOfPoint();
                    Imgproc.goodFeaturesToTrack(flowGray, corners, 40, 0.01, 4, mask);
                    flowPoints = new MatOfPoint2f(corners.toArray());
                    mask.release();
                }
            }
        } finally {
            flowGray.copyTo(lastFlowGray);
        }
    }

    /**
     * Every other picture, check if those are still their clothes colours in their box. If not, someone stepped in front
     * of them and the points went with that person, so we put their box back where the last look found them and wait
     * there. (The colours are quick to check, but the light changes them, so while nobody's near them we keep their
     * colours up to date.)
     */
    private void checkStillThem(Mat frame, long now) {
        Track t = them;
        if (t == null || hiddenSince > 0 || ++pictures % 2 != 0) {
            return;
        }
        Rect inView = intersect(t.rect(), new Rect(0, 0, frameWidth, frameHeight));
        float[] colours = inView.width < 8 || inView.height < 8 ? null : PersonDetector.clothes(frame, CAMERA_GIVES_RGB, inView);
        if (colours == null) {
            return;
        }
        boolean someoneOver = false;
        for (Track other : tracks) {
            someoneOver |= other != t && PersonDetector.overlap(other.rect(), t.rect()) > 0.2;
        }
        double nowAlike = PersonDetector.sameClothes(t.colours, colours);
        stillLooksLikeThem = nowAlike < 0 || nowAlike >= STILL_THEM_CLOTHES; // (only for telemetry)
        if (!someoneOver) { // nobody near them: just keep up with how their clothes look in this light
            if (t.colours == null) {
                t.colours = colours;
            } else {
                for (int k = 0; k < colours.length; k++) {
                    t.colours[k] = 0.8f * t.colours[k] + 0.2f * colours[k];
                }
            }
            return;
        }
        if (nowAlike >= 0 && nowAlike < SAME_COLOURS) {
            hiddenSince = now;
            if (atLastLook != null) {
                t.x = atLastLook.x;
                t.y = atLastLook.y;
                t.width = atLastLook.width;
                t.height = atLastLook.height;
            }
        }
    }

    private static double median(double[] v) {
        double[] c = v.clone();
        java.util.Arrays.sort(c);
        return c[c.length / 2];
    }

    private static Point middle(List<Point> points) {
        double x = 0;
        double y = 0;
        for (Point p : points) {
            x += p.x;
            y += p.y;
        }
        return new Point(x / points.size(), y / points.size());
    }

    /** How far the whole picture slid sideways since the last one. We use the background and blank out the person. */
    private void measureSlide(Mat frame) {
        Imgproc.resize(frame, tiny, new Size(80, 60), 0, 0, Imgproc.INTER_AREA);
        Imgproc.cvtColor(tiny, gray, frame.channels() == 4 ? Imgproc.COLOR_RGBA2GRAY : Imgproc.COLOR_RGB2GRAY);
        gray.convertTo(tiny, CvType.CV_32F);
        Core.subtract(tiny, Core.mean(tiny), tiny);
        Track t = them;
        if (t != null) {
            double k = 80.0 / frameWidth;
            Rect hide = intersect(new Rect((int) ((t.x - 0.15 * t.width) * k), (int) ((t.y - 0.15 * t.height) * k),
                    (int) Math.ceil(1.3 * t.width * k), (int) Math.ceil(1.3 * t.height * k)), new Rect(0, 0, 80, 60));
            if (hide.area() > 0 && hide.area() < 0.85 * 80 * 60) {
                tiny.submat(hide).setTo(new Scalar(0));
            }
        }
        slide = lastTiny.empty() ? 0 : Imgproc.phaseCorrelate(lastTiny, tiny).x * frameWidth / 80.0;
        if (Math.abs(slide) > 0.3 * frameWidth) {
            slide = 0; // (a jump that big has to be a mistake)
        }
        tiny.copyTo(lastTiny);
    }

    private static Rect intersect(Rect a, Rect b) {
        int x1 = Math.max(a.x, b.x);
        int y1 = Math.max(a.y, b.y);
        int x2 = Math.min(a.x + a.width, b.x + b.width);
        int y2 = Math.min(a.y + a.height, b.y + b.height);
        return new Rect(x1, y1, Math.max(0, x2 - x1), Math.max(0, y2 - y1));
    }

    // ===================== THE DETECTOR'S AND CHECKER'S THREADS =====================

    /**
     * The part of the picture a zoomed-in look looks at: a square around them (a bit bigger than them, at least
     * MIN_ZOOM_PX across, so at most twice as big as the detector's own size), or null to look at all of it (nobody
     * picked, or they're big enough already).
     */
    static Rect zoomArea(Rect near, int width, int height) {
        if (near == null || near.height > ZOOM_BELOW * height) {
            return null;
        }
        int side = (int) Math.min(Math.min(width, height), Math.max(MIN_ZOOM_PX, Math.max(1.4 * near.height, 3 * near.width)));
        int x = Math.max(0, Math.min(width - side, near.x + near.width / 2 - side / 2));
        int y = Math.max(0, Math.min(height - side, near.y + near.height / 2 - side / 2));
        return new Rect(x, y, side, side);
    }

    private void runDetector() {
        while (!closed) {
            Mat frame;
            float[] wanted;
            Rect near;
            Rect zoomAt;
            double atX;
            double atY;
            double atGrown;
            synchronized (handoff) {
                while (waiting == null && !closed) {
                    try {
                        handoff.wait();
                    } catch (InterruptedException e) {
                        return;
                    }
                }
                if (closed) {
                    return;
                }
                frame = waiting;
                wanted = wantedLook;
                near = wantedNear;
                zoomAt = zoomNear;
                atX = lookMovedX;
                atY = lookMovedY;
                atGrown = lookGrown;
                waiting = null;
                busy = true;
            }
            try {
                // Every other look, zoomed in on where they are (see ZOOM_LOOKS); the rest, the whole picture.
                Rect zoom = ZOOM_LOOKS && lookRound % 2 == 1 ? zoomArea(zoomAt, frame.cols(), frame.rows()) : null;
                List<Rect> people;
                List<Double> scores;
                if (zoom != null) {
                    Mat part = frame.submat(zoom);
                    List<Rect> found = detector.find(part, CAMERA_GIVES_RGB, MIN_SCORE);
                    List<Double> foundScores = detector.lastScores();
                    part.release();
                    people = new ArrayList<>();
                    scores = new ArrayList<>();
                    for (int i = 0; i < found.size(); i++) {
                        Rect r = found.get(i);
                        // (A box cut off by the edge of the zoomed-in part is only part of someone: the whole-picture
                        // looks see all of them.)
                        boolean cut = (r.x <= 2 && zoom.x > 0) || (r.y <= 2 && zoom.y > 0)
                                || (r.x + r.width >= zoom.width - 2 && zoom.x + zoom.width < frame.cols())
                                || (r.y + r.height >= zoom.height - 2 && zoom.y + zoom.height < frame.rows());
                        if (!cut) {
                            people.add(new Rect(r.x + zoom.x, r.y + zoom.y, r.width, r.height));
                            scores.add(i < foundScores.size() ? foundScores.get(i) : 1.0);
                        }
                    }
                } else {
                    people = detector.find(frame, CAMERA_GIVES_RGB, MIN_SCORE);
                    scores = detector.lastScores();
                }
                List<float[]> looks = new ArrayList<>();
                for (Rect p : people) {
                    looks.add(detector.describe(frame, CAMERA_GIVES_RGB, p));
                }
                // We only measure the pose of whoever's most likely them, because that's the slow part of a look.
                int measured = -1;
                double poseCm = -1;
                double feetRow = -1;
                if (near != null || wanted != null) {
                    double bestScore = Double.NEGATIVE_INFINITY;
                    for (int i = 0; i < people.size(); i++) {
                        Rect p = people.get(i);
                        double same = PersonDetector.samePerson(wanted, looks.get(i));
                        double away = near == null ? 0 : Math.abs(p.x + p.width / 2.0 - (near.x + near.width / 2.0)) / Math.max(p.width, near.width);
                        double score = (same < 0 ? 0.7 : same) - 0.2 * Math.min(3, away);
                        if (score > bestScore) {
                            bestScore = score;
                            measured = i;
                        }
                    }
                    if (measured >= 0) {
                        double[] reading = detector.poseReading(frame, CAMERA_GIVES_RGB, people.get(measured), focal());
                        poseCm = reading[0];
                        feetRow = reading[0] > 0 ? reading[1] : -1;
                    }
                }
                // Faces: everyone we don't know by their face yet, and everyone else every few looks (to check it's still them).
                List<float[]> faces = new ArrayList<>();
                List<Rect> known = faceKnown;
                for (Rect p : people) {
                    boolean skip = lookRound % 6 != 0 && people.size() == 1; // (with others about, faces tell them apart)
                    if (skip) {
                        skip = false;
                        for (Rect k : known) {
                            skip |= PersonDetector.overlap(k, p) > 0.5;
                        }
                    }
                    faces.add(skip ? null : detector.face(frame, CAMERA_GIVES_RGB, p));
                }
                latestLook = new Look(people, looks, scores, faces, measured, poseCm, feetRow, atX, atY, atGrown, zoom);
                lookRound++;
            } catch (RuntimeException e) {
                lastError = "Person detector: " + e.getMessage();
            } finally {
                frame.release();
                synchronized (handoff) {
                    busy = false;
                }
            }
        }
    }

    /** Sends every box that needs checking to the pose model, all in one picture, if it's free. */
    private void askForChecks(Mat frame, long now) {
        List<Track> due = new ArrayList<>();
        for (Track t : tracks) {
            boolean unasked = t.confirmed == null;
            boolean retry = Boolean.FALSE.equals(t.confirmed) && now >= t.nextCheck;
            if (t.hits >= CONFIRM_HITS && !t.checking && (unasked || retry) && t.hits > t.checkedAtHits) {
                due.add(t);
            }
        }
        if (due.isEmpty()) {
            return;
        }
        synchronized (checkHandoff) {
            if (checkFrame != null || checkBusy) {
                return;
            }
            List<Rect> boxes = new ArrayList<>();
            for (Track t : due) {
                t.checking = true;
                t.checkedAtHits = t.hits;
                boxes.add(t.rect());
            }
            checkFrame = frame.clone();
            checkTracks = due;
            checkBoxes = boxes;
            checkHandoff.notifyAll();
        }
    }

    private void runChecker() {
        while (!closed) {
            Mat frame;
            List<Track> asked;
            List<Rect> boxes;
            synchronized (checkHandoff) {
                while (checkFrame == null && !closed) {
                    try {
                        checkHandoff.wait();
                    } catch (InterruptedException e) {
                        return;
                    }
                }
                if (closed) {
                    return;
                }
                frame = checkFrame;
                asked = checkTracks;
                boxes = checkBoxes;
                checkFrame = null;
                checkBusy = true;
            }
            boolean[] people = new boolean[asked.size()];
            try {
                for (int i = 0; i < boxes.size(); i++) {
                    Rect b = intersect(boxes.get(i), new Rect(0, 0, frame.cols(), frame.rows()));
                    people[i] = b.width >= 8 && b.height >= 8 && checker.looksLikePerson(frame, CAMERA_GIVES_RGB, b);
                }
            } catch (RuntimeException e) {
                // If a check fails it counts as "not a person", and we ask again soon.
            } finally {
                frame.release();
                for (int i = 0; i < asked.size(); i++) {
                    answers.add(new Object[] {asked.get(i), people[i]});
                }
                synchronized (checkHandoff) {
                    checkBusy = false;
                }
            }
        }
    }

    // ===================== DRAWING ON THE DRIVER STATION VIEW =====================

    @Override
    public void onDrawFrame(Canvas canvas, int onscreenWidth, int onscreenHeight,
                            float scaleBmpPxToCanvasPx, float scaleCanvasDensity, Object userContext) {
        if (textPaint == null) {
            highlightPaint = outline(Color.YELLOW, 6);
            boxPaint = outline(Color.GREEN, 8);
            peoplePaint = outline(Color.WHITE, 3);
            textPaint = new Paint();
            textPaint.setColor(Color.WHITE);
            textPaint.setAntiAlias(true);
            textPaint.setShadowLayer(4, 0, 0, Color.BLACK);
        }
        float s = scaleBmpPxToCanvasPx;
        textPaint.setTextSize(22 * scaleCanvasDensity);
        List<Rect> people = shownPeople;
        List<String> labels = shownLabels;
        for (int i = 0; i < people.size(); i++) { // everyone in view, with who they are (same as on the laptop)
            Rect p = people.get(i);
            canvas.drawRect(p.x * s, p.y * s, (p.x + p.width) * s, (p.y + p.height) * s, peoplePaint);
            String label = i < labels.size() ? labels.get(i) : "";
            if (!label.isEmpty()) {
                canvas.drawText(label, p.x * s, Math.max(24 * scaleCanvasDensity, p.y * s - 8 * scaleCanvasDensity), textPaint);
            }
        }
        Rect b = getBox();
        Target t = latest;
        if (b != null) {
            canvas.drawRect(b.x * s, b.y * s, (b.x + b.width) * s, (b.y + b.height) * s, boxPaint);
            String who = followedLabel().isEmpty() ? "Following" : "Following " + followedLabel();
            canvas.drawText(who, b.x * s, Math.max(24 * scaleCanvasDensity, b.y * s - 8 * scaleCanvasDensity), textPaint);
        } else if (t.known) {
            canvas.drawText("Lost them - looking", 10 * scaleCanvasDensity, 60 * scaleCanvasDensity, textPaint);
        }
        Rect h = highlightedBox;
        if (showHighlight && h != null && (b == null || PersonDetector.overlap(h, b) < 0.9)) {
            canvas.drawRect(h.x * s, h.y * s, (h.x + h.width) * s, (h.y + h.height) * s, highlightPaint);
            canvas.drawText("LB/RB: pick who to follow (yellow), A: follow them", 10 * scaleCanvasDensity, 30 * scaleCanvasDensity, textPaint);
        } else if (showHighlight && h == null && b == null) {
            canvas.drawText("No one in view yet", 10 * scaleCanvasDensity, 30 * scaleCanvasDensity, textPaint);
        }
    }

    private static Paint outline(int color, float width) {
        Paint paint = new Paint();
        paint.setColor(color);
        paint.setStyle(Paint.Style.STROKE);
        paint.setStrokeWidth(width);
        paint.setAntiAlias(true);
        return paint;
    }

    // ===================== MODEL FILES =====================

    /** Unpacks the person detector's model and the pose model next to it (the detector looks for it there). */
    private static String unpackPersonModels(Context context) {
        unpackModel(context, PersonDetector.POSE_FILE);
        unpackModel(context, PersonDetector.REID_FILE);
        unpackModel(context, PersonDetector.FACE_FILE);
        unpackModel(context, PersonDetector.FACE_ID_FILE);
        return unpackModel(context, PersonDetector.MODEL_FILE);
    }

    /** OpenCV can only load a model from a normal file, so the first time we copy it out of the app. */
    private static String unpackModel(Context context, String name) {
        File file = new File(context.getFilesDir(), name);
        if (file.exists() && file.length() > 0) {
            return file.getAbsolutePath();
        }
        try (InputStream in = context.getAssets().open(name); OutputStream out = new FileOutputStream(file)) {
            byte[] buffer = new byte[64 * 1024];
            for (int n = in.read(buffer); n > 0; n = in.read(buffer)) {
                out.write(buffer, 0, n);
            }
            return file.getAbsolutePath();
        } catch (IOException e) {
            throw new RuntimeException("Could not unpack " + name + ": " + e.getMessage(), e);
        }
    }

    // ===================== REMEMBERING PEOPLE =====================

    /**
     * The people WallE has met, like the laptop app's FaceMemory remembers faces. Each one is a number ("Person 3") and a
     * few descriptions of how they look (PersonDetector.describe) from different sides. It's kept in a small file so WallE
     * still remembers them after it's turned off. We don't save pictures of anyone, just the numbers that describe them.
     */
    static final class PersonMemory {
        private static final int MAGIC = 0x57414C50;   // "WALP", so we know the file is ours
        private static final int VERSION = 4;          // (if we change how people are described, bump this so it starts fresh)
        private static final int MOST_FACES = 8;       // how many face descriptions we keep per person
        private static final double NEW_FACE_VIEW = 0.8;
        private static final int MOST_LOOKS = 8;       // how many descriptions we keep per person
        private static final int MOST_PEOPLE = 100;
        private static final double NEW_LOOK = 0.85;   // a description that matches all of theirs less than this is a new view of them

        private final File file;
        private final List<Integer> numbers = new ArrayList<>();
        private final List<List<float[]>> looks = new ArrayList<>();
        private final List<List<float[]>> faces = new ArrayList<>();
        private int nextNumber = 1;
        private boolean facesWork = true;

        /** False in a tracker without the face models: then we go by bodies alone. */
        synchronized boolean facesWork() {
            return facesWork;
        }

        synchronized void setFacesWork(boolean work) {
            facesWork = work;
        }
        private boolean changed;

        PersonMemory(File file) {
            this.file = file;
            try {
                load();
            } catch (IOException | RuntimeException e) {
                numbers.clear(); // (the file is broken, so start fresh; it gets replaced at the next save)
                looks.clear();
                faces.clear();
                nextNumber = 1;
            }
        }

        synchronized int size() {
            return numbers.size();
        }

        /** Returns {number of the person this description is most like (0 = none), how alike (0..1), the next person's}. */
        synchronized double[] best(float[] description) {
            return bestOf(looks, description, false);
        }

        /** The same for a face (only people whose face we know count). */
        synchronized double[] bestFace(float[] face) {
            return bestOf(faces, face, true);
        }

        synchronized List<float[]> facesOf(int number) {
            int i = numbers.indexOf(number);
            List<float[]> copy = new ArrayList<>();
            if (i >= 0) {
                for (float[] f : faces.get(i)) {
                    copy.add(f.clone());
                }
            }
            return copy;
        }

        /** How alike this description is to the person with this number (their closest view), -1 if we don't know them. */
        synchronized double likeness(int number, float[] description) {
            int i = numbers.indexOf(number);
            double best = -1;
            if (i >= 0) {
                for (float[] d : looks.get(i)) {
                    best = Math.max(best, PersonDetector.samePerson(d, description));
                }
            }
            return best;
        }

        synchronized boolean hasFace(int number) {
            int i = numbers.indexOf(number);
            return i >= 0 && !faces.get(i).isEmpty();
        }

        private double[] bestOf(List<List<float[]>> all, float[] description, boolean isFace) {
            double[] best = {0, -1, -1};
            for (int i = 0; i < numbers.size(); i++) {
                double theirs = -1;
                for (float[] d : all.get(i)) {
                    theirs = Math.max(theirs, isFace ? PersonDetector.sameFace(d, description) : PersonDetector.samePerson(d, description));
                }
                if (theirs > best[1]) {
                    best[2] = best[1];
                    best[0] = numbers.get(i);
                    best[1] = theirs;
                } else if (theirs > best[2]) {
                    best[2] = theirs;
                }
            }
            return best;
        }

        /** Adds a view of this person's face if it's not like the ones we have (as they turn, or the light changes). */
        synchronized void learnFace(int number, float[] face) {
            int i = numbers.indexOf(number);
            if (i < 0 || face == null || faces.get(i).size() >= MOST_FACES) {
                return;
            }
            for (float[] f : faces.get(i)) {
                if (PersonDetector.sameFace(f, face) >= NEW_FACE_VIEW) {
                    return;
                }
            }
            faces.get(i).add(face.clone());
            changed = true;
        }

        /** Remembers someone new and returns their number. */
        synchronized int remember(float[] description, float[] face) {
            if (numbers.size() >= MOST_PEOPLE) { // (if it's full, forget the first person we remembered)
                numbers.remove(0);
                looks.remove(0);
                faces.remove(0);
            }
            int number = nextNumber++;
            List<float[]> theirs = new ArrayList<>();
            theirs.add(description.clone());
            numbers.add(number);
            looks.add(theirs);
            List<float[]> theirFaces = new ArrayList<>();
            if (face != null) {
                theirFaces.add(face.clone());
            }
            faces.add(theirFaces);
            changed = true;
            return number;
        }

        /** Adds a description of this person if it shows them from a side we don't have yet. */
        synchronized void learn(int number, float[] description) {
            int i = numbers.indexOf(number);
            if (i < 0 || looks.get(i).size() >= MOST_LOOKS) {
                return;
            }
            for (float[] look : looks.get(i)) {
                if (PersonDetector.samePerson(look, description) >= NEW_LOOK) {
                    return;
                }
            }
            looks.get(i).add(description.clone());
            changed = true;
        }

        synchronized void forgetAll() {
            numbers.clear();
            looks.clear();
            faces.clear();
            nextNumber = 1;
            changed = true;
            save();
        }

        /** Writes the file if anything changed. It writes a new file first, so a power cut can't leave us with half a file. */
        synchronized void save() {
            if (!changed) {
                return;
            }
            File temp = new File(file.getPath() + ".tmp");
            try (java.io.DataOutputStream out = new java.io.DataOutputStream(new java.io.BufferedOutputStream(new FileOutputStream(temp)))) {
                out.writeInt(MAGIC);
                out.writeInt(VERSION);
                out.writeInt(nextNumber);
                out.writeInt(numbers.size());
                for (int i = 0; i < numbers.size(); i++) {
                    out.writeInt(numbers.get(i));
                    writeAll(out, looks.get(i));
                    writeAll(out, faces.get(i));
                }
            } catch (IOException e) {
                return; // (we'll try again at the next save)
            }
            if (temp.renameTo(file) || (file.delete() && temp.renameTo(file))) {
                changed = false;
            }
        }

        private void load() throws IOException {
            if (!file.exists()) {
                return;
            }
            try (java.io.DataInputStream in = new java.io.DataInputStream(new java.io.BufferedInputStream(new java.io.FileInputStream(file)))) {
                int version = in.readInt() == MAGIC ? in.readInt() : -1;
                if (version != VERSION) {
                    return; // (it's a different version, so start fresh: older files can have one person's look saved under another's number)
                }
                nextNumber = in.readInt();
                int people = in.readInt();
                for (int p = 0; p < people; p++) {
                    numbers.add(in.readInt());
                    int n = in.readInt();
                    List<float[]> theirs = new ArrayList<>();
                    for (int k = 0; k < n; k++) {
                        float[] look = new float[in.readInt()];
                        for (int j = 0; j < look.length; j++) {
                            look[j] = in.readFloat();
                        }
                        theirs.add(look);
                    }
                    looks.add(theirs);
                    faces.add(readAll(in));
                }
            }
        }

        private static void writeAll(java.io.DataOutputStream out, List<float[]> all) throws IOException {
            out.writeInt(all.size());
            for (float[] d : all) {
                out.writeInt(d.length);
                for (float f : d) {
                    out.writeFloat(f);
                }
            }
        }

        private static List<float[]> readAll(java.io.DataInputStream in) throws IOException {
            int n = in.readInt();
            List<float[]> all = new ArrayList<>();
            for (int k = 0; k < n; k++) {
                float[] d = new float[in.readInt()];
                for (int j = 0; j < d.length; j++) {
                    d[j] = in.readFloat();
                }
                all.add(d);
            }
            return all;
        }
    }

    // ===================== THE PERSON DETECTOR =====================

    /**
     * Finds people in a picture with NanoDet-Plus, a small, fast object detector from the OpenCV model zoo. It's
     * trained on 80 kinds of things and we only use its "person" answers. The model file is
     * object_detection_nanodet_2022nov.onnx in TeamCode/src/main/assets.
     *
     * The tracker above uses it to find people, check each one with the pose model, and measure how far away they
     * are. It's not thread-safe, so only use each one from one thread (the tracker makes one per thread).
     */
    public static class PersonDetector {

        public static final String MODEL_FILE = "object_detection_nanodet_2022nov.onnx";

        private static final int INPUT = 416;                 // the model looks at a 416 x 416 picture
        private static final int[] STRIDES = {8, 16, 32};
        private static final int CLASSES = 80;
        private static final int PERSON = 0;
        private static final int REG_MAX = 7;                 // each box side is spread over 8 distance steps
        /** How sure (0..1) it has to be that it's a person. Strict enough that a cone or a coat doesn't count. */
        public static final double MIN_SCORE = 0.4;
        private static final double SAME_PERSON = 0.5;        // boxes that overlap this much are the same person
        private static final Scalar MEAN = new Scalar(103.53, 116.28, 123.675);
        private static final Scalar STD = new Scalar(57.375, 57.12, 58.395);

        private final Net net;
        private final List<String> outputs;
        private final Net pose;                               // null if its model file isn't there
        private final Net reid;                               // null if its model file isn't there
        private final List<String> poseOutputs;

        /** MediaPipe Pose (from the OpenCV model zoo). It goes in the same folder as the detector's model. */
        public static final String POSE_FILE = "pose_estimation_mediapipe_2023mar.onnx";

        /**
         * OSNet-AIN x0.25, a tiny person re-identification network (Zhou, Yang, Cavallaro and Xiang, ICCV 2019 and
         * TPAMI 2021) from the Torchreid model zoo (MIT licence), turned into ONNX for OpenCV. It gives 512 numbers that
         * describe how someone looks, and it was trained on lots of real camera footage, so it still knows them when the
         * light changes (clothes colours don't). Same folder as the detector's model.
         */
        public static final String REID_FILE = "person_reid_osnet_ain_x0_25.onnx";
        private static final int REID_SIZE = 512;

        public PersonDetector(String modelPath) {
            net = Dnn.readNet(modelPath);
            outputs = net.getUnconnectedOutLayersNames();
            java.io.File poseFile = new java.io.File(new java.io.File(modelPath).getParentFile(), POSE_FILE);
            pose = poseFile.exists() ? Dnn.readNet(poseFile.getPath()) : null;
            java.io.File reidFile = new java.io.File(new java.io.File(modelPath).getParentFile(), REID_FILE);
            reid = reidFile.exists() ? Dnn.readNet(reidFile.getPath()) : null;
            poseOutputs = pose == null ? null : pose.getUnconnectedOutLayersNames();
            java.io.File faceFile = new java.io.File(new java.io.File(modelPath).getParentFile(), FACE_FILE);
            java.io.File faceIdFile = new java.io.File(new java.io.File(modelPath).getParentFile(), FACE_ID_FILE);
            if (faceFile.exists() && faceIdFile.exists()) {
                faceFinder = FaceDetectorYN.create(faceFile.getPath(), "", new Size(160, 160), 0.6f, 0.3f, 5);
                faceReader = FaceRecognizerSF.create(faceIdFile.getPath(), "");
            } else {
                faceFinder = null;
                faceReader = null;
            }
        }

        /**
         * FACES (as the laptop app does it): YuNet finds a face, and SFace turns it into 128 numbers, which stay alike for
         * the same person whatever they're wearing. Both are from the OpenCV model zoo, in the same folder as the detector.
         */
        public static final String FACE_FILE = "face_detection_yunet_2023mar.onnx";
        public static final String FACE_ID_FILE = "face_recognition_sface_2021dec.onnx";
        /** Their eyes have to be at least this many camera pixels apart (about 2.5 m away) for their face to count. */
        public static final double MIN_FACE_EYES = Double.parseDouble(System.getProperty("walle.minFaceEyes", "10"));
        /** How sure YuNet has to be it's a face, and how far turned away it can be (nose off the middle, per eye gap). */
        private static final double FACE_SCORE = 0.8;
        private static final double FACE_MAX_TURN = 0.3;
        private final FaceDetectorYN faceFinder;
        private final FaceRecognizerSF faceReader;

        /**
         * Their face (SFace's 128 numbers, length 1), if it's clearly in view near the top of their box (camera
         * pixels), facing WallE and close enough. Null if not.
         */
        public float[] face(Mat picture, boolean rgb, Rect person) {
            if (faceFinder == null) {
                return null;
            }
            // (Their head is at the top of their box. If the box is only part of them, it's still the top.)
            int h = (int) Math.min(person.height * 0.45, person.width * 1.4);
            Rect head = intersect(new Rect(person.x - person.width / 8, person.y - h / 10, person.width + person.width / 4, h + h / 10),
                    new Rect(0, 0, picture.cols(), picture.rows()));
            return faceIn(picture, rgb, head);
        }

        /** Their face, if there's one clearly in this part of the picture (see face()). */
        public float[] faceIn(Mat picture, boolean rgb, Rect area) {
            if (faceFinder == null || area.width < 16 || area.height < 16) {
                return null;
            }
            long start = System.nanoTime();
            Mat img = new Mat();
            Mat faces = new Mat();
            Mat aligned = new Mat();
            Mat feature = new Mat();
            try {
                // Faces are small in WallE's picture, so we make the head area bigger first (YuNet finds them better).
                double scale = Math.max(1, Math.min(4, 200.0 / Math.max(area.width, area.height)));
                Imgproc.resize(picture.submat(area), img, new Size(), scale, scale, Imgproc.INTER_LINEAR);
                if (img.channels() == 4) {
                    Imgproc.cvtColor(img, img, rgb ? Imgproc.COLOR_RGBA2BGR : Imgproc.COLOR_BGRA2BGR);
                } else if (rgb) {
                    Imgproc.cvtColor(img, img, Imgproc.COLOR_RGB2BGR);
                }
                faceFinder.setInputSize(new Size(img.cols(), img.rows()));
                faceFinder.detect(img, faces);
                int best = -1;
                for (int i = 0; i < faces.rows(); i++) {
                    if (best < 0 || faces.get(i, 14)[0] > faces.get(best, 14)[0]) {
                        best = i;
                    }
                }
                if (best < 0) {
                    return null;
                }
                float[] raw = new float[15];
                faces.row(best).get(0, 0, raw);
                double eyes = Math.hypot(raw[4] - raw[6], raw[5] - raw[7]);
                if (raw[14] < FACE_SCORE || eyes / scale < MIN_FACE_EYES
                        || Math.abs(raw[8] - (raw[4] + raw[6]) / 2) / eyes > FACE_MAX_TURN) {
                    return null; // (not sure it's a face, too far away, or turned away)
                }
                faceReader.alignCrop(img, faces.row(best), aligned);
                faceReader.feature(aligned, feature);
                float[] v = new float[(int) feature.total()];
                feature.get(0, 0, v);
                double length = 0;
                for (float f : v) {
                    length += f * f;
                }
                length = Math.sqrt(length) + 1e-9;
                for (int i = 0; i < v.length; i++) {
                    v[i] /= length;
                }
                return v;
            } catch (RuntimeException e) {
                return null;
            } finally {
                img.release();
                faces.release();
                aligned.release();
                feature.release();
                slowDownLikeTheHub(start);
            }
        }

        /** True if the face models are there (the face files are next to the detector's). */
        public boolean facesWork() {
            return faceFinder != null;
        }

        /** How alike two faces are (face()): the same person is usually over 0.36 (SFace's own line); -1 if unknown. */
        public static double sameFace(float[] a, float[] b) {
            if (a == null || b == null || a.length != b.length) {
                return -1;
            }
            double dot = 0;
            for (int i = 0; i < a.length; i++) {
                dot += a[i] * b[i];
            }
            return dot;
        }

        /** The people in a BGR picture (boxes in that picture's pixels), most sure first. */
        public List<Rect> find(Mat bgr) {
            return find(bgr, false, MIN_SCORE);
        }

        /**
         * The people in a picture (boxes in that picture's pixels) it's at least minScore sure of, most sure first.
         * @param rgb true if the picture is RGB or RGBA (like FTC gives us), false if it's BGR
         */
        /** How sure the detector was (0..1) of each person the last find() returned, in the same order. */
        public List<Double> lastScores() {
            return new ArrayList<>(lastScores);
        }

        private final List<Double> lastScores = new ArrayList<>();

        public List<Rect> find(Mat picture, boolean rgb, double minScore) {
            long start = System.nanoTime();
            List<Rect> people = look(picture, rgb, minScore);
            slowDownLikeTheHub(start); // (only does anything in the WallE Simulator)
            return people;
        }

        /**
         * Does the pose model find a person's body in this box? (Says yes if there's no pose model to ask.) The detector on
         * its own sometimes thinks a plain wall, a coat or a chair is a person; the pose model was only trained on people's
         * bodies, so it doesn't find one there.
         */
        public boolean looksLikePerson(Mat picture, boolean rgb, Rect box) {
            if (pose == null) {
                return true;
            }
            long start = System.nanoTime();
            // (Yes if it found enough of a body to measure. Really close up, with only their middle in view, a wider square
            // shows the model more of a body's shape, so we try that too.)
            boolean body = poseDistance(picture, rgb, box, picture.cols(), CHECK, null) > 0
                    || poseDistance(picture, rgb, box, picture.cols(), CHECK_WIDER, null) > 0;
            slowDownLikeTheHub(start);
            return body;
        }

        /**
         * How far a person is, from their pose: {distance (cm), the row their feet are on (picture pixels)}. MediaPipe Pose
         * finds 33 points on their body (heels, knees, hips, shoulders, head...), both where they are in the picture and
         * where they are in 3D in metres, which it learnt from lots of photos of people. Then OpenCV's solvePnP works out
         * how far away a body like that has to be to look like this. It works whatever pose they're in, even with their
         * feet or head out of the picture. Distance -1 if it isn't sure. The feet row is the lowest of their heels and toes
         * the pose model found (-1 if not in view): where their feet touch the floor gives us their distance too, and it's
         * more accurate than the bottom of the detector's box.
         * @param focal the camera's focal length in this picture's pixels
         */
        public double[] poseReading(Mat picture, boolean rgb, Rect box, double focal) {
            double[] feetRow = {-1};
            if (pose == null) {
                return new double[] {-1, -1};
            }
            long start = System.nanoTime();
            double cm = poseDistance(picture, rgb, box, focal, MEASURE, feetRow);
            slowDownLikeTheHub(start);
            return new double[] {cm, feetRow[0]};
        }

        private static final int MEASURE = 0;
        private static final int CHECK = 1;
        private static final int CHECK_WIDER = 2;

        /** how: MEASURE (the framing we learnt the cut-off fix with), CHECK, or CHECK_WIDER (see looksLikePerson). */
        private double poseDistance(Mat picture, boolean rgb, Rect box, double focal, int how, double[] feetRow) {
            int w = picture.cols();
            int h = picture.rows();
            // A square around them, which is what MediaPipe expects (bigger when they're cut off, so it can see a body's shape).
            double edge = how == MEASURE ? 0.01 : 0.03;
            boolean cut = box.y <= edge * h || box.y + box.height >= (1 - edge) * h;
            double side = Math.max(box.height, box.width) * (cut ? (how == CHECK_WIDER ? 2.2 : 1.6) : 1.25);
            double x0 = box.x + box.width / 2.0 - side / 2;
            double y0 = box.y + box.height / 2.0 - side / 2;
            double k = POSE_INPUT / side;
            Mat move = new Mat(2, 3, CvType.CV_64F);
            move.put(0, 0, k, 0, -x0 * k, 0, k, -y0 * k);
            Mat crop = new Mat();
            List<Mat> results = new ArrayList<>();
            try {
                Imgproc.warpAffine(picture, crop, move, new Size(POSE_INPUT, POSE_INPUT), Imgproc.INTER_AREA,
                        Core.BORDER_CONSTANT, new Scalar(0, 0, 0, 0));
                if (!rgb) {
                    Imgproc.cvtColor(crop, crop, Imgproc.COLOR_BGR2RGB);
                } else if (crop.channels() == 4) {
                    Imgproc.cvtColor(crop, crop, Imgproc.COLOR_RGBA2RGB);
                }
                crop.convertTo(crop, CvType.CV_32FC3, 1 / 255.0);
                pose.setInput(crop.reshape(1, new int[] {1, POSE_INPUT, POSE_INPUT, 3}));
                pose.forward(results, poseOutputs);
                Mat where = null;
                Mat world = null;
                double sure = 0;
                for (Mat r : results) {
                    long n = r.total();
                    if (n == 39 * 5) {
                        where = r;
                    } else if (n == 39 * 3) {
                        world = r;
                    } else if (n == 1) {
                        sure = r.get(new int[] {0, 0})[0];
                    }
                }
                if (where == null || world == null || sure < 0.5) {
                    return -1;
                }
                float[] at = new float[39 * 5];
                float[] real = new float[39 * 3];
                where.reshape(1, 1).get(0, 0, at);
                world.reshape(1, 1).get(0, 0, real);
                List<Point3> body = new ArrayList<>();
                List<Point> seen = new ArrayList<>();
                for (int j = 0; j < 33; j++) {
                    double visible = 1 / (1 + Math.exp(-at[j * 5 + 3]));
                    double x = at[j * 5] / k + x0;
                    double y = at[j * 5 + 1] / k + y0;
                    if (visible >= 0.5 && x >= 0 && y >= 0 && x < w && y < h) {
                        body.add(new Point3(real[j * 3], real[j * 3 + 1], real[j * 3 + 2]));
                        Point straight = straighten(x, y, w, h); // (as if the lens didn't bend straight lines)
                        seen.add(straight);
                        if (feetRow != null && j >= FIRST_FOOT_POINT && y < FEET_EDGE * h && box.y + box.height < FEET_EDGE * h) {
                            feetRow[0] = Math.max(feetRow[0], straight.y); // (heels and toes are points 29 to 32)
                        }
                    }
                }
                if (body.size() < 6) {
                    return -1;
                }
                Mat camera = new Mat(3, 3, CvType.CV_64F);
                camera.put(0, 0, focal, 0, w / 2.0, 0, focal, h / 2.0, 0, 0, 1);
                Mat turn = new Mat();
                Mat at3d = new Mat();
                MatOfPoint3f bodyPoints = new MatOfPoint3f(body.toArray(new Point3[0]));
                MatOfPoint2f seenPoints = new MatOfPoint2f(seen.toArray(new Point[0]));
                boolean solved;
                if (PNP.equals("ransac")) {
                    // (RANSAC: tries small sets of points and keeps the answer most points agree with, so a few points the
                    // pose model got wrong don't pull it off; then refines it on those points.)
                    Mat inliers = new Mat();
                    solved = Calib3d.solvePnPRansac(bodyPoints, seenPoints, camera, new MatOfDouble(), turn, at3d, false,
                            100, 8.0f, 0.99, inliers, Calib3d.SOLVEPNP_SQPNP);
                    if (solved && inliers.rows() >= 6) {
                        List<Point3> goodBody = new ArrayList<>();
                        List<Point> goodSeen = new ArrayList<>();
                        for (int r = 0; r < inliers.rows(); r++) {
                            int i = (int) inliers.get(r, 0)[0];
                            goodBody.add(body.get(i));
                            goodSeen.add(seen.get(i));
                        }
                        Calib3d.solvePnPRefineLM(new MatOfPoint3f(goodBody.toArray(new Point3[0])),
                                new MatOfPoint2f(goodSeen.toArray(new Point[0])), camera, new MatOfDouble(), turn, at3d);
                    }
                    inliers.release();
                } else {
                    solved = Calib3d.solvePnP(bodyPoints, seenPoints, camera, new MatOfDouble(), turn, at3d, false, Calib3d.SOLVEPNP_SQPNP);
                    if (solved && PNP.equals("lm")) {
                        Calib3d.solvePnPRefineLM(bodyPoints, seenPoints, camera, new MatOfDouble(), turn, at3d);
                    }
                }
                // How far their hips are, ahead plus to the side (the camera looks level, so height doesn't matter). When they're
                // cut off by the picture it reads a bit close, so we fix it with CUT_OFF_POSE_READS, which we learnt from recordings.
                double cm = 100 * Math.hypot(at3d.get(0, 0)[0], at3d.get(2, 0)[0]);
                return solved ? (cut ? cm / CUT_OFF_POSE_READS : cm) : -1;
            } catch (RuntimeException e) {
                return -1;
            } finally {
                crop.release();
                move.release();
                for (Mat r : results) {
                    r.release();
                }
            }
        }

        private static final int POSE_INPUT = 256;
        /**
         * How their pose becomes a distance (OpenCV): "lm" = solvePnP (SQPnP), then refined with solvePnPRefineLM (a little
         * more accurate on recordings); "sqpnp" = without refining; "ransac" = solvePnPRansac, which was less accurate.
         */
        static final String PNP = System.getProperty("walle.pnp", "lm");
        /** Even out the light (OpenCV's CLAHE) before the detector looks: for dim or uneven light. */
        static final boolean CLAHE_LOOKS = Boolean.getBoolean("walle.clahe");
        private final org.opencv.imgproc.CLAHE clahe = Imgproc.createCLAHE(2.0, new Size(8, 8));
        private static final int FIRST_FOOT_POINT = 29;
        /** Their heels and toes, and the detector's box, have to end above this fraction of the picture height to count. */
        private static final double FEET_EDGE = 0.985;
        /**
         * When a person is cut off by the picture, the pose distance comes out this many times what it is with all of
         * them in view (so it reads close). We got this from 351 pictures of a realistic person in the WallE Simulator, facing it.
         */
        private static final double CUT_OFF_POSE_READS = 0.949;

        /** The WallE Simulator runs on a laptop, way faster than the Control Hub. This makes a look take as long as on the Hub. */
        private static void slowDownLikeTheHub(long start) {
            double slower = Double.parseDouble(System.getProperty("walle.sim.hubSlowdown", "1"));
            if (slower > 1) {
                try {
                    Thread.sleep((long) ((System.nanoTime() - start) / 1e6 * (slower - 1)));
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }
        }

        private List<Rect> look(Mat picture, boolean rgb, double minScore) {
            // Shrink it to fit in a 416 x 416 square, keeping its shape, and fill the rest with black bars.
            int newWidth = INPUT;
            int newHeight = INPUT;
            if (picture.rows() > picture.cols()) {
                newWidth = (int) (INPUT * (double) picture.cols() / picture.rows());
            } else {
                newHeight = (int) (INPUT * (double) picture.rows() / picture.cols());
            }
            int top = (INPUT - newHeight) / 2;
            int left = (INPUT - newWidth) / 2;
            Mat rgbPicture = new Mat();
            Mat square = new Mat();
            Mat blob = null;
            List<Mat> results = new ArrayList<>();
            try {
                // The model wants RGB. We shrink first so there's less to convert.
                Imgproc.resize(picture, square, new Size(newWidth, newHeight), 0, 0, Imgproc.INTER_AREA);
                if (!rgb) {
                    Imgproc.cvtColor(square, rgbPicture, Imgproc.COLOR_BGR2RGB);
                } else if (square.channels() == 4) {
                    Imgproc.cvtColor(square, rgbPicture, Imgproc.COLOR_RGBA2RGB);
                } else {
                    square.copyTo(rgbPicture);
                }
                if (CLAHE_LOOKS) { // (on the lightness only, so colours stay as they are)
                    Mat lab = new Mat();
                    List<Mat> parts = new ArrayList<>();
                    Imgproc.cvtColor(rgbPicture, lab, Imgproc.COLOR_RGB2Lab);
                    Core.split(lab, parts);
                    clahe.apply(parts.get(0), parts.get(0));
                    Core.merge(parts, lab);
                    Imgproc.cvtColor(lab, rgbPicture, Imgproc.COLOR_Lab2RGB);
                    lab.release();
                    for (Mat m : parts) {
                        m.release();
                    }
                }
                Core.copyMakeBorder(rgbPicture, square, top, INPUT - newHeight - top, left, INPUT - newWidth - left,
                        Core.BORDER_CONSTANT, new Scalar(0, 0, 0));
                square.convertTo(square, CvType.CV_32FC3);
                Core.subtract(square, MEAN, square);
                Core.divide(square, STD, square);
                blob = Dnn.blobFromImage(square);
                net.setInput(blob);
                net.forward(results, outputs);
                lastScores.clear();
                return people(results, top, left, (double) picture.cols() / newWidth, (double) picture.rows() / newHeight,
                        picture.cols(), picture.rows(), minScore, lastScores);
            } finally {
                rgbPicture.release();
                square.release();
                if (blob != null) {
                    blob.release();
                }
                for (Mat m : results) {
                    m.release();
                }
            }
        }

        /** Turns the model's output into person boxes, and only keeps the best one when boxes overlap. */
        private static List<Rect> people(List<Mat> results, int top, int left, double scaleX, double scaleY, int width, int height,
                                         double minScore, List<Double> keptScores) {
            List<double[]> found = new ArrayList<>(); // {score, x1, y1, x2, y2}
            int bins = REG_MAX + 1;
            for (int level = 0; level < STRIDES.length; level++) {
                int stride = STRIDES[level];
                int cells = (int) Math.ceil((double) INPUT / stride);
                int count = cells * cells;
                float[] scores = new float[count * CLASSES];
                float[] sides = new float[count * 4 * bins];
                results.get(2 * level).get(new int[] {0, 0, 0}, scores);
                results.get(2 * level + 1).get(new int[] {0, 0, 0}, sides);
                for (int i = 0; i < count; i++) {
                    double score = scores[i * CLASSES + PERSON];
                    if (score < minScore) {
                        continue;
                    }
                    double cx = (i % cells) * stride + 0.5 * (stride - 1);
                    double cy = (i / cells) * stride + 0.5 * (stride - 1);
                    double x1 = (cx - side(sides, i, 0, bins) * stride - left) * scaleX;
                    double y1 = (cy - side(sides, i, 1, bins) * stride - top) * scaleY;
                    double x2 = (cx + side(sides, i, 2, bins) * stride - left) * scaleX;
                    double y2 = (cy + side(sides, i, 3, bins) * stride - top) * scaleY;
                    x1 = Math.max(0, x1);
                    y1 = Math.max(0, y1);
                    x2 = Math.min(width, x2);
                    y2 = Math.min(height, y2);
                    if (x2 > x1 && y2 > y1) {
                        found.add(new double[] {score, x1, y1, x2, y2});
                    }
                }
            }
            Collections.sort(found, (a, b) -> Double.compare(b[0], a[0]));
            List<Rect> kept = new ArrayList<>();
            for (double[] f : found) {
                Rect r = new Rect((int) f[1], (int) f[2], (int) (f[3] - f[1]), (int) (f[4] - f[2]));
                boolean newPerson = true;
                for (Rect k : kept) {
                    if (overlap(r, k) > SAME_PERSON) {
                        newPerson = false;
                        break;
                    }
                }
                if (newPerson) {
                    kept.add(r);
                    keptScores.add(f[0]);
                }
            }
            return kept;
        }

        /** How far one side is from the cell's centre: the average over its 8 steps (softmax). */
        private static double side(float[] values, int cell, int side, int bins) {
            int start = (cell * 4 + side) * bins;
            double max = Double.NEGATIVE_INFINITY;
            for (int b = 0; b < bins; b++) {
                max = Math.max(max, values[start + b]);
            }
            double total = 0;
            double weighted = 0;
            for (int b = 0; b < bins; b++) {
                double e = Math.exp(values[start + b] - max);
                total += e;
                weighted += e * b;
            }
            return weighted / total;
        }

        /** How much two boxes overlap: shared area divided by combined area (0..1). */
        /**
         * What a person's clothes look like: colour histograms (hue and saturation, from Swain and Ballard's colour
         * indexing, 1991) of the middle of their top half and their bottom half. We compare these (sameClothes) every
         * other picture to spot someone stepping in front of who we're following. Null if the box is too small.
         */
        public static float[] clothes(Mat picture, boolean rgb, Rect box) {
            Rect inside = new Rect(0, 0, picture.cols(), picture.rows());
            int x0 = Math.max(inside.x, box.x + box.width / 5);
            int x1 = Math.min(inside.width, box.x + box.width * 4 / 5);
            int y0 = Math.max(0, box.y + box.height / 10);
            int y1 = Math.min(inside.height, box.y + box.height * 9 / 10);
            if (x1 - x0 < 6 || y1 - y0 < 12) {
                return null;
            }
            Mat part = picture.submat(new Rect(x0, y0, x1 - x0, y1 - y0));
            Mat hsv = new Mat();
            float[] out = new float[2 * CLOTHES_BINS];
            try {
                if (part.channels() == 4) {
                    Imgproc.cvtColor(part, hsv, rgb ? Imgproc.COLOR_RGBA2RGB : Imgproc.COLOR_BGRA2BGR);
                    Imgproc.cvtColor(hsv, hsv, rgb ? Imgproc.COLOR_RGB2HSV : Imgproc.COLOR_BGR2HSV);
                } else {
                    Imgproc.cvtColor(part, hsv, rgb ? Imgproc.COLOR_RGB2HSV : Imgproc.COLOR_BGR2HSV);
                }
                int middle = box.y + box.height / 2 - y0; // (top half is the shirt, bottom half is the trousers)
                middle = Math.max(1, Math.min(hsv.rows() - 1, middle));
                Mat[] halves = {hsv.rowRange(0, middle), hsv.rowRange(middle, hsv.rows())};
                for (int h = 0; h < 2; h++) {
                    Mat hist = new Mat();
                    // (Only hue and saturation, so changes in the light matter less. And we skip the darkest pixels because their
                    // colour is mostly noise.)
                    Mat lit = new Mat();
                    Core.inRange(halves[h], new Scalar(0, 0, 40), new Scalar(180, 256, 256), lit);
                    Imgproc.calcHist(java.util.Collections.singletonList(halves[h]), new MatOfInt(0, 1), lit, hist, new MatOfInt(12, 4),
                            new MatOfFloat(0, 180, 0, 256));
                    lit.release();
                    float[] v = new float[CLOTHES_BINS];
                    hist.reshape(1, 1).get(0, 0, v);
                    double sum = 0;
                    for (float f : v) {
                        sum += f;
                    }
                    for (int k = 0; k < CLOTHES_BINS; k++) {
                        out[h * CLOTHES_BINS + k] = (float) (v[k] / Math.max(1, sum));
                    }
                    hist.release();
                }
                return out;
            } finally {
                hsv.release();
            }
        }

        private static final int CLOTHES_BINS = 12 * 4;

        /** How alike two people's clothes are: 1 is the same colours, 0 is nothing alike (Bhattacharyya coefficient). */
        /**
         * How someone looks (camera pixels box): OSNet's 512 numbers (length 1, so we can compare them), or their
         * clothes colours if the OSNet model file isn't there. Null if the box is too small.
         */
        public float[] describe(Mat picture, boolean rgb, Rect box) {
            if (reid == null) {
                return clothes(picture, rgb, box);
            }
            Rect r = intersect(box, new Rect(0, 0, picture.cols(), picture.rows()));
            if (r.width < 8 || r.height < 16) {
                return null;
            }
            long start = System.nanoTime();
            Mat crop = new Mat();
            Mat blob = null;
            try {
                // It wants the person 128 wide and 256 tall, RGB, scaled like ImageNet pictures.
                Imgproc.resize(picture.submat(r), crop, new Size(128, 256), 0, 0, Imgproc.INTER_LINEAR);
                if (crop.channels() == 4) {
                    Imgproc.cvtColor(crop, crop, rgb ? Imgproc.COLOR_RGBA2RGB : Imgproc.COLOR_BGRA2BGR);
                }
                crop.convertTo(crop, CvType.CV_32FC3, 1 / 255.0);
                Scalar mean = rgb ? new Scalar(0.485, 0.456, 0.406) : new Scalar(0.406, 0.456, 0.485);
                Scalar spread = rgb ? new Scalar(0.229, 0.224, 0.225) : new Scalar(0.225, 0.224, 0.229);
                Core.subtract(crop, mean, crop);
                Core.divide(crop, spread, crop);
                blob = Dnn.blobFromImage(crop, 1.0, new Size(128, 256), new Scalar(0, 0, 0), !rgb, false);
                reid.setInput(blob);
                Mat out = reid.forward();
                float[] v = new float[REID_SIZE];
                out.reshape(1, 1).get(0, 0, v);
                out.release();
                double length = 0;
                for (float f : v) {
                    length += f * f;
                }
                length = Math.sqrt(length) + 1e-9;
                for (int i = 0; i < v.length; i++) {
                    v[i] /= length;
                }
                return v;
            } catch (RuntimeException e) {
                return null;
            } finally {
                crop.release();
                if (blob != null) {
                    blob.release();
                }
                slowDownLikeTheHub(start);
            }
        }

        /** How alike two people look (describe()): about 1 the same person, lower for someone else; -1 if unknown. */
        public static double samePerson(float[] a, float[] b) {
            if (a == null || b == null || a.length != b.length) {
                return -1;
            }
            if (a.length != REID_SIZE) {
                return sameClothes(a, b); // (no OSNet model: clothes colours)
            }
            double dot = 0;
            for (int i = 0; i < a.length; i++) {
                dot += a[i] * b[i];
            }
            return dot;
        }

        /** Moves a description a little (by k) toward a new one, as they turn or the light changes. */
        public static void blend(float[] into, float[] next, float k) {
            if (into == null || next == null || into.length != next.length) {
                return;
            }
            double length = 0;
            for (int i = 0; i < into.length; i++) {
                into[i] = (1 - k) * into[i] + k * next[i];
                length += into[i] * into[i];
            }
            if (into.length == REID_SIZE) { // (OSNet's are kept at length 1)
                length = Math.sqrt(length) + 1e-9;
                for (int i = 0; i < into.length; i++) {
                    into[i] /= length;
                }
            }
        }

        public static double sameClothes(float[] a, float[] b) {
            if (a == null || b == null) {
                return -1;
            }
            double[] half = new double[2];
            for (int k = 0; k < a.length; k++) {
                half[k / CLOTHES_BINS] += Math.sqrt(a[k] * b[k]);
            }
            return Math.min(half[0], half[1]); // (both halves have to match: the same shirt with different trousers isn't them)
        }

        public static double overlap(Rect a, Rect b) {
            int w = Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x);
            int h = Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y);
            if (w <= 0 || h <= 0) {
                return 0;
            }
            double shared = (double) w * h;
            return shared / (a.area() + b.area() - shared);
        }
    }
}
