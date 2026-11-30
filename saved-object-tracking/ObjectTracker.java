package org.firstinspires.ftc.teamcode;

// Android and FTC parts (only used on the robot: drawing on the Driver Station, reading the model file).
import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;

import org.firstinspires.ftc.robotcore.internal.camera.calibration.CameraCalibration;
import org.firstinspires.ftc.vision.VisionProcessor; // plugs our code into FTC's camera system
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfFloat;
import org.opencv.core.MatOfInt;
import org.opencv.core.MatOfByte;
import org.opencv.core.MatOfPoint;
import org.opencv.core.MatOfDMatch;
import org.opencv.core.MatOfKeyPoint;
import org.opencv.core.MatOfPoint2f;
import org.opencv.core.MatOfPoint3f;
import org.opencv.core.MatOfDouble;
import org.opencv.core.DMatch;
import org.opencv.core.KeyPoint;
import org.opencv.calib3d.Calib3d;
import org.opencv.features2d.BFMatcher;
import org.opencv.features2d.Feature2D;
import org.opencv.features2d.SIFT;
import org.opencv.core.Point;
import org.opencv.core.Point3;
import org.opencv.core.Rect;                         // a box: x, y, width, height
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.dnn.Net;
import org.opencv.dnn.Dnn;
import org.opencv.imgproc.Imgproc;                   // image tools
import org.opencv.video.KalmanFilter;
import org.opencv.video.TrackerVit;                  // the object tracker (a small neural network)
import org.opencv.video.Video;                       // optical flow
import org.opencv.video.TrackerVit_Params;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * Follows one object in the webcam picture and works out how far away it is.
 *
 * SETTING IT: fit the yellow box roughly around the object and press A. The box snaps to the object's
 * outline and we keep a snapshot of it. If the object stands on the floor and its bottom is in view, its
 * distance is measured from where it meets the floor (the camera is CAMERA_HEIGHT_CM up, looking level),
 * so it can be any distance away. Otherwise it must be SET_DISTANCE_CM away.
 *
 * EACH PICTURE:
 *  1. WHERE: a small neural network (VitTrack, from the OpenCV model zoo) follows the object. It copes with
 *     the object turning, getting nearer or farther, and the lighting changing. The object is only lost
 *     when the network itself is unsure for a moment, or a person is standing over it.
 *  2. HOW FAR: the snapshot is fitted at a few sizes around the network's box. The size that fits best
 *     gives the distance (half the size = twice as far). Only the object's own edges are compared, not
 *     the background round it.
 *  3. LOST: the whole picture is searched for the snapshot until it's found twice in the same place.
 *     Meanwhile we keep a guess at where it is (it moves with the picture as WallE turns), which says
 *     which way it went.
 *  4. PEOPLE: a person detector (PersonDetector) runs in the background. If the object is a person, the
 *     detector's box is followed and their distance comes from where their feet meet the floor.
 *
 * Everything runs on a smaller copy of the picture (400 x 300), so it's quick on the Control Hub.
 * FTC calls processFrame() for every picture, and onDrawFrame() for the Driver Station camera view.
 */
public class ObjectTracker implements VisionProcessor {

    // ===================== SETTINGS =====================

    /** How far the object must be (cm) when you set it, if its distance can't be measured from the floor. */
    public static final double SET_DISTANCE_CM = 60;

    /** The webcam is in WallE's left eye: this far left of the robot's centre line (cm). */
    public static final double CAMERA_LEFT_OF_CENTER_CM = 10;

    /** How wide the webcam sees, side to side (degrees). Logitech C270 is about 60, C920 about 70. */
    public static final double CAMERA_FOV_DEG = 70;

    /**
     * How high the webcam's lens (WallE's left eye) is above the floor (cm); it must look straight ahead.
     * Distances to things on the floor are measured from where they meet it. 0 = unknown: never do that.
     */
    public static final double CAMERA_HEIGHT_CM = 73;

    /** The neural network's confidence (0..1) below which it isn't sure it's still on the object... */
    private static final double MIN_CONFIDENCE = 0.3;
    /** ...and for this many pictures in a row, the object counts as lost. */
    private static final int LOST_AFTER = 5;

    /** The snapshot must fit at least this well (0..1) to measure the distance, and to find it again. */
    private static final double GOOD_FIT = 0.4;
    private static final double FIND_FIT = 0.45;

    /** Keep extra snapshots (up to MAX_SNAPSHOTS) when the object looks this many times bigger or smaller. */
    private static final double NEW_SNAPSHOT_RATIO = 1.33;
    private static final int MAX_SNAPSHOTS = 6;

    /** Work on a copy of the picture this many pixels wide. */
    private static final int WORK_WIDTH = 400;

    /** Run the tracking network every this many pictures; follow points on the object (optical flow) in between. */
    private static final int NETWORK_EVERY = 3;

    /** Look for people this often (pictures), and every other picture while following a person. */
    private static final int PERSON_CHECK_EVERY = 5;
    private static final int PERSON_FOLLOW_CHECK_EVERY = 2;
    /**
     * Their clothes match at least this well (PersonDetector.sameClothes) if it could be them; this well to be sure,
     * and found again anywhere in the picture. (On recordings: them 0.71 to 0.98, someone else up to 0.71.)
     */
    private static final double SAME_CLOTHES = 0.6;
    private static final double SURE_CLOTHES = 0.75;
    /**
     * Like the laptop app: a person isn't lost just because the network is unsure for a moment. They're kept while a
     * look found them in the last this many pictures, and lost if no look has found them for PERSON_TRUST pictures.
     */
    private static final int PERSON_HOLD = 20;
    private static final int PERSON_TRUST = 90;
    /** A person set close up is recognised when they step back, for this many looks after it's set (about 10 s). */
    private static final int LATE_PERSON_LOOKS = 60;
    /** A person's keypoints are matched to a snapshot only within this much of its size (any further: too few match). */
    private static final double SNAPSHOT_WITHIN = 1.8;
    /** With both, their feet count for this much and their pose for the rest (the feet are measured about twice as exactly). */
    private static final double FEET_WEIGHT = 0.8;
    /**
     * A person's distance is to the front of their body: half an adult's chest depth (ANSUR II, the US Army's 2012
     * survey of 6,068 adults: about 24 cm) in front of their hips, which is what their pose measures to.
     */
    private static final double BODY_HALF_DEPTH_CM = 12;
    /** Standing, their toes (the nearest of the pose's heel and toe points) are this far in front of their hips. */
    private static final double TOES_AHEAD_CM = 7;

    /** FTC gives the camera's pictures in RGB (or RGBA). */
    private static final boolean CAMERA_GIVES_RGB = true;

    /** The model file, packed in TeamCode/src/main/assets. */
    private static final String MODEL_FILE = "object_tracking_vittrack_2023sep.onnx";

    // ===================== WHAT THE OPMODE READS =====================

    /** Everything the OpMode needs to know about the object in the latest picture. */
    public static class Target {
        public final boolean seen;          // false = not set, or lost (then centerX and distanceCm are where it was last seen)
        public final double centerX;        // middle of the object, in camera pixels from the left
        public final double distanceCm;     // how far it is from the camera
        public final int frameWidth;        // camera picture width
        /**
         * Where the object would be (pixels from the left) if it were straight ahead of the ROBOT'S
         * centre: a little right of the middle, because the camera is in the left eye. Steer to it.
         */
        public final double straightAheadX;
        public final boolean known;         // an object has been set (even if it's lost right now)
        public final double match;          // how well it fits its snapshot (0..1)
        public final boolean person;        // the object is a person
        /**
         * While it's lost: where it went. -1 = out of view to the left, 1 = to the right, 2 = out of the bottom
         * of the picture (right in front of WallE), 0 = it should still be in view (hidden behind something).
         */
        public final int exitSide;

        Target(boolean seen, double centerX, double distanceCm, int frameWidth, double straightAheadX,
               boolean known, double match, boolean person, int exitSide) {
            this.seen = seen;
            this.centerX = centerX;
            this.distanceCm = distanceCm;
            this.frameWidth = frameWidth;
            this.straightAheadX = straightAheadX;
            this.known = known;
            this.match = match;
            this.person = person;
            this.exitSide = exitSide;
        }
    }

    // ===================== STATE =====================

    private final String modelPath;
    private int frameWidth = 640;            // the camera's picture
    private int frameHeight = 480;
    private double toWork = 0.625;           // camera pixels -> work pixels
    private int workWidth = 400;
    private int workHeight = 300;

    // The yellow aim box (camera pixels). Its centre starts in the middle of the picture (-1).
    private volatile int aimWidth = 140;
    private volatile int aimHeight = 140;
    private volatile double aimCenterX = -1;
    private volatile double aimCenterY = -1;
    private volatile boolean aimVisible = true;

    // Requests from the OpMode, done by the camera thread on the next picture.
    private volatile boolean setRequested;
    private volatile boolean forgetRequested;
    private volatile boolean onFloor = true; // is the object (to be set) standing on the floor?

    // The object (camera thread only). Boxes are in work pixels.
    private TrackerVit tracker;
    private volatile Rect box;               // where it is now, or null when lost
    private volatile boolean known;          // an object has been set
    private double scale = 1;                // its size compared with when it was set (2 = twice as big)
    private double setCm = SET_DISTANCE_CM;  // how far it was when it was set: distance = setCm / scale
    private volatile boolean setFromFloor;   // was setCm measured from the floor?
    private double lastHeight;               // the network's box height last picture (for when the snapshot doesn't fit)
    private double fit;                      // how well the snapshot fitted this picture (0..1)
    private int unsure;                      // pictures in a row the network has been unsure
    private int sinceNetwork;                // pictures since the network last ran
    private double measuredScale = 1;        // the size when it was last measured...
    private double measuredHeight = 1;       // ...and the network's box's height then...
    private Rect measuredBox;                // ...and where it was (the snapshot's box)
    private MatOfPoint2f flowPoints = new MatOfPoint2f(); // points on the object, followed by optical flow...
    private final Mat flowGray = new Mat();  // ...from this picture...
    private Rect flowBox;                    // ...where its box was
    private int ratioLearnt;                 // pictures sizeVsNetwork has been learnt from
    private double sizeVsNetwork = 1;        // the snapshot's box height / the network's (they're boxed a bit differently)
    private boolean personOver;              // the last look saw a person over the object
    private int lostFor;                     // pictures it's been lost (0 = following it)
    private Rect candidate;                  // a possible find while searching, waiting to be seen again
    private final List<Snapshot> snapshots = new ArrayList<>(); // biggest first

    // Where it was last seen, and which way it went.
    private double lastCenterX;              // camera pixels
    private double lastDistanceCm;
    private double moveX;                    // how fast it was moving sideways (camera pixels a picture, smoothed)
    private double guessX;                   // lost: where we guess it is now (camera pixels, may be off the picture)
    private int wentTo;                      // lost: -1 left, 1 right, 2 below, 0 not out of view (as far as we know)
    private int waitedInView;                // lost: pictures we've guessed it's back in view without finding it
    private volatile boolean leavingBelow;   // it's cut off by the bottom of the picture and nearly out of view
    private volatile boolean fillsPicture;   // it's cut off on opposite sides: closer than we can measure

    // The whole picture's sideways slide (WallE turning), from a tiny grey copy of it.
    private final Mat tiny = new Mat();
    private final Mat lastTiny = new Mat();
    private double slide;                    // this picture, camera pixels, + = right

    // People (the detector runs on its own thread, so the camera thread never waits for it).
    private final PersonDetector personDetector;  // null = don't check
    private final ExecutorService personThread;
    private Future<Look> personLook;              // a look in progress...
    private Mat lookPicture;                      // ...of this picture (camera size)
    private Rect lookedAt;                        // ...when the object was here (work pixels, null if lost)
    private boolean ignoreLook;                   // the object was forgotten since that look started
    private int sinceLook;
    private int looksSinceSet;
    private int personHits;                       // looks that found a person where the object is
    private int sameInARow;
    private float[] theirClothes;                 // the person's clothes' colours (PersonDetector.clothes), learnt as they're followed
    private int sinceThem;                        // pictures since a look last found them
    private boolean hidden;                       // someone else is in front of them: hold where they were
    private int sincePoints = 99;                 // pictures since a person's keypoints last measured their distance                       // looks in a row that found a person the same shape as it
    private volatile boolean isPerson;
    private Rect lastPerson;                      // the person's box when last found (work pixels)
    private double sureWidth;                     // how wide they were (work pixels) when we were last sure how far...
    private double sureWidthCm;                   // ...they were (from their pose or feet)
    private double poseFactor = 1;                // their pose's distance times this is right (they're bigger or smaller than average)
    private int personMisses;                     // looks in a row that saw people, but not them
    private Mat cameraFrame;                      // the camera's picture now (only during processFrame)

    // Pictures reused every frame (work size), so the Control Hub doesn't run out of memory.
    private final Mat small = new Mat();
    private final Mat bgr = new Mat();
    private final Mat gray = new Mat();
    private final Mat edges = new Mat();
    private final Mat padded = new Mat();    // edges with a blank border: objects can be part out of view
    private final Mat template = new Mat();
    private final Mat weights = new Mat();
    private final Mat result = new Mat();
    private boolean edgesReady;             // edges/padded are this picture's
    private int padX;
    private int padY;

    private volatile Target latest = new Target(false, 0, 0, 640, 320, false, 0, false, 0);
    private volatile String lastError;       // the last thing that went wrong in the camera code, or null

    /** A grey picture of the object plus a margin, taken at one size, and which part of it is the object. */
    private static class Snapshot {
        final Mat picture;
        final Mat objectOnly; // 1 on the object (and just round its outline), 0.5 on the background
        final Rect object;    // where the object is in the picture
        final double scale;   // its size then, compared with when it was set
        final MatOfKeyPoint points = new MatOfKeyPoint(); // its keypoints (on the object only)...
        final Mat descriptors = new Mat();                // ...and what each looks like

        Snapshot(Mat picture, Mat objectOnly, Rect object, double scale) {
            this.picture = picture;
            this.objectOnly = objectOnly;
            this.object = object;
            this.scale = scale;
        }
    }

    /** Where the snapshot fitted best at one size. */
    private static class Match {
        final Rect box;
        final double scale;
        final double fit;

        Match(Rect box, double scale, double fit) {
            this.box = box;
            this.scale = scale;
            this.fit = fit;
        }
    }

    // For drawing on the Driver Station (made the first time they're needed).
    private Paint aimPaint;
    private Paint boxPaint;
    private Paint textPaint;

    /** On the robot. @param context hardwareMap.appContext, used to unpack the model files the first time */
    public ObjectTracker(Context context) {
        this(unpackModel(context, MODEL_FILE), unpackPersonModels(context));
    }

    /**
     * With the model files' paths (the WallE Simulator and the laptop app use this).
     * @param personModelPath the person detector's model, or null to not check for people
     */
    public ObjectTracker(String modelPath, String personModelPath) {
        this.modelPath = modelPath;
        personDetector = personModelPath == null ? null : new PersonDetector(personModelPath);
        personThread = personModelPath == null ? null : Executors.newSingleThreadExecutor(r -> {
            Thread t = new Thread(r, "person detector");
            t.setDaemon(true);
            return t;
        });
    }

    // ===================== CONTROLS (called by the OpMode) =====================

    /** Follow whatever is inside the aim box. */
    public void setObject() {
        setRequested = true;
    }

    /** Forget the object. */
    public void forgetObject() {
        forgetRequested = true;
    }

    public void resizeAimWidth(int change) {
        aimWidth = Math.max(20, Math.min(frameWidth, aimWidth + change));
    }

    public void resizeAimHeight(int change) {
        aimHeight = Math.max(20, Math.min(frameHeight, aimHeight + change));
    }

    /** Move the aim box (camera pixels; + = right/down). */
    public void moveAim(double dx, double dy) {
        aimCenterX = Math.max(0, Math.min(frameWidth, aimCenter(true) + dx));
        aimCenterY = Math.max(0, Math.min(frameHeight, aimCenter(false) + dy));
    }

    /** The yellow aim box, in camera pixels. */
    public Rect aimBox() {
        double cx = aimCenter(true);
        double cy = aimCenter(false);
        return new Rect((int) Math.round(cx - aimWidth / 2.0), (int) Math.round(cy - aimHeight / 2.0), aimWidth, aimHeight);
    }

    private double aimCenter(boolean x) {
        double c = x ? aimCenterX : aimCenterY;
        return c >= 0 ? c : (x ? frameWidth : frameHeight) / 2.0;
    }

    public void setAimVisible(boolean visible) {
        aimVisible = visible;
    }

    public boolean isAimVisible() {
        return aimVisible;
    }

    /** Where the object is now (camera pixels), or null. */
    public Rect getBox() {
        Rect b = box;
        return b == null ? null : toCamera(b);
    }

    public Target getTarget() {
        return latest;
    }

    /** Is the object you're about to set standing on the floor? (Default yes.) Say no for a table, shelf or stand. */
    public void setOnFloor(boolean onFloor) {
        this.onFloor = onFloor;
    }

    public boolean isOnFloor() {
        return onFloor;
    }

    /** Was the object's distance measured from the floor when it was set (false: taken as SET_DISTANCE_CM)? */
    public boolean wasSetFromFloor() {
        return setFromFloor;
    }

    /** How far away the floor is at the bottom of the aim box (cm), before you press A; -1 if it can't be measured. */
    public double aimFloorDistanceCm() {
        return bottomOnFloorCm(toWork(aimBox()));
    }

    /** It's cut off by the bottom of the picture and almost out of view: WallE is as close as it can see it. */
    public boolean isLeavingBelow() {
        return leavingBelow;
    }

    /** It's cut off by the picture on opposite sides: closer than its size can tell us. */
    public boolean fillsPicture() {
        return fillsPicture;
    }

    /** The last error in the camera code (shown on telemetry), or null if all is well. */
    public String getLastError() {
        return lastError;
    }

    /** Stop the person detector's thread. Call when the OpMode ends. */
    public void close() {
        if (personThread != null) {
            personThread.shutdownNow();
        }
    }

    // ===================== CAMERA THREAD =====================

    @Override
    public void init(int width, int height, CameraCalibration calibration) {
        frameWidth = width;
        frameHeight = height;
        toWork = (double) WORK_WIDTH / width;
        workWidth = WORK_WIDTH;
        workHeight = (int) Math.round(height * toWork);
    }

    @Override
    public Object processFrame(Mat frame, long captureTimeNanos) {
        cameraFrame = frame;
        // Shrink to work size. FTC gives pictures in RGB; the tracker was trained on BGR.
        Imgproc.resize(frame, small, new Size(workWidth, workHeight), 0, 0, Imgproc.INTER_AREA);
        Imgproc.cvtColor(small, bgr, frame.channels() == 4 ? Imgproc.COLOR_RGBA2BGR : Imgproc.COLOR_RGB2BGR);
        Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY);

        if (forgetRequested) {
            forgetRequested = false;
            forget();
        }
        if (setRequested) {
            setRequested = false;
            set();
        }
        if (known) {
            try {
                measureSlide();
                edgesReady = false; // (made when they're needed: most pictures don't)
                if (lostFor == 0) {
                    follow();
                } else {
                    search();
                }
                lookForPeople();
            } catch (RuntimeException e) {
                // Something went wrong in OpenCV: count the object as lost (it will be looked for again)
                // rather than stopping the camera, and say what happened on the Driver Station.
                lastError = String.valueOf(e.getMessage());
                lose();
            }
        }
        latest = makeTarget();
        cameraFrame = null; // FTC reuses it for the next picture
        return null;
    }

    // ===================== SETTING IT =====================

    private void set() {
        forget();
        Rect aim = toWork(aimBox());
        Rect start = snapToObject(aim);
        int aimBottom = aim.y + aim.height;
        if (onFloor && start.y + start.height < aimBottom - 0.3 * aim.height) {
            // On the floor, you fit the box down to where it meets the floor. The cut-out can miss thin legs
            // (a chair's), which would put its bottom too high and its distance too far: keep your bottom.
            start = new Rect(start.x, start.y, start.width, aimBottom - start.y);
        }
        if (start.width < 6 || start.height < 6) {
            return; // too small to follow
        }
        addSnapshot(start, 1.0);
        scale = 1.0;
        double floorCm = onFloor ? bottomOnFloorCm(start) : -1;
        setFromFloor = floorCm > 0;
        setCm = setFromFloor ? floorCm : SET_DISTANCE_CM;
        lastDistanceCm = setCm;
        startTrackerAt(start, bgr);
        checkForPersonNow(start);
        known = true; // only once the tracker has started
    }

    private void forget() {
        box = null;
        known = false;
        lostFor = 0;
        candidate = null;
        ignoreLook = personLook != null; // it's still using its picture: let it finish, then ignore it
        looksSinceSet = 0;
        personHits = 0;
        sameInARow = 0;
        sincePoints = 99;
        theirClothes = null;
        sinceThem = 0;
        hidden = false;
        personOver = false;
        isPerson = false;
        lastPerson = null;
        sureWidth = 0;
        poseFactor = 1;
        personMisses = 0;
        for (Snapshot s : snapshots) {
            s.picture.release();
            s.objectOnly.release();
        }
        snapshots.clear();
    }

    /** Start (or restart) the neural network on this box, in this picture, and count it as found. */
    private void startTrackerAt(Rect place, Mat picture) {
        if (tracker == null) { // load the network once; restarting it on a new box is then quick
            TrackerVit_Params params = new TrackerVit_Params();
            params.set_net(modelPath);
            tracker = TrackerVit.create(params);
        }
        Rect inView = clip(place);
        tracker.init(picture, inView);
        flowBox = null; // (the next picture uses the network)
        sinceNetwork = 0;
        sizeVsNetwork = 1;
        ratioLearnt = 0;
        smoother = null; // a fresh start
        box = place;
        lastHeight = inView.height;
        lostFor = 0;
        unsure = 0;
        candidate = null;
    }

    // ===================== FOLLOWING IT =====================

    private void follow() {
        Rect found = new Rect();
        // Every other picture, the network (the slow part) is skipped: points on the object are followed instead
        // (optical flow), which says how far it moved and how much bigger it got.
        boolean byFlow = ++sinceNetwork < NETWORK_EVERY && followByFlow(found);
        boolean sure;
        if (byFlow) {
            sure = true;
        } else {
            sinceNetwork = 0;
            sure = tracker.update(bgr, found) && tracker.getTrackingScore() >= MIN_CONFIDENCE
                    && found.width > 0 && found.height > 0;
        }
        unsure = sure ? 0 : unsure + 1;
        if (isPerson) {
            sinceThem++;
        }
        boolean holding = isPerson && sinceThem < PERSON_HOLD; // (a look found them a moment ago: keep them)
        if (isPerson && hidden) {
            // Someone else is in front of them: the network would follow them instead. Hold where they were (and how
            // far) until a look finds them again, as you would; lost if they don't come back out.
            if (sinceThem > PERSON_TRUST / 2) {
                lose();
            }
            return;
        }
        if ((unsure >= LOST_AFTER && !holding) || (isPerson && sinceThem > PERSON_TRUST)) {
            lose();
            return;
        }
        if (!sure) {
            return; // a moment's doubt: keep the last box and distance
        }
        if (isPerson && !byFlow && theirClothes != null && lastPerson != null) {
            // Each of the network's pictures: are those still their clothes in its box? If not, someone has stepped in
            // front of them and the network has gone with them: hold where they were instead.
            double alike = PersonDetector.sameClothes(theirClothes, PersonDetector.clothes(bgr, false, found));
            if (alike >= 0 && alike < SAME_CLOTHES - 0.1) {
                hidden = true;
                box = lastPerson.clone();
                return;
            }
        }
        if (isPerson) {
            // Between the detector's looks (on the Control Hub a look takes about half a second), their distance
            // follows the network's box: taller = nearer. Each look then measures it from their feet and pose.
            boolean cutOff = found.y <= 0.02 * workHeight || found.y + found.height >= 0.98 * workHeight;
            if (box != null && lastHeight > 0 && found.height > 0 && !cutOff) {
                // (Not with their head or feet out of the picture: how tall they look then means nothing.)
                lastDistanceCm *= Math.max(0.8, Math.min(1.25, lastHeight / found.height));
                scale = setCm / lastDistanceCm;
            }
            sincePoints++;
            if (cutOff && !byFlow && nearestSnapshot(setCm / lastDistanceCm) < Math.log(SNAPSHOT_WITHIN)) {
                // Close up (their head or feet out of the picture), their height can't change and their pose is hard
                // to see: their clothes' keypoints, matched to a snapshot of them at a known distance, say how near.
                double byPoints = scaleFromPoints(found, 12, setCm / lastDistanceCm, 1.6);
                if (byPoints > 0) {
                    lastDistanceCm = 0.4 * lastDistanceCm + 0.6 * setCm / byPoints;
                    scale = setCm / lastDistanceCm;
                    sincePoints = 0;
                    if (lastKept >= 15) {
                        maybeSnapshotPerson(found); // (matched surely: a snapshot at this size reaches nearer still)
                    }
                }
            }
            lastHeight = found.height;
            box = found;
            rememberPoints(found);
            return;
        }
        if (byFlow && smoother != null && measuredBox != null) {
            // Between the network's pictures: the filter carries on from how fast the size was changing, nudged by
            // how much the points spread apart. (Its size is measured on the network's pictures.)
            // (From the last real measurement: how much the network's box has grown since. Both are the network's
            // boxes, followed by the points: the snapshot's box is shaped differently.)
            double grew = (double) found.height / measuredHeight;
            scale = smoothed(measuredScale * grew, 0.08, -1);
            box = new Rect((int) Math.round(found.x + found.width / 2.0 - measuredBox.width * grew / 2),
                    (int) Math.round(found.y + found.height / 2.0 - measuredBox.height * grew / 2),
                    (int) Math.round(measuredBox.width * grew), (int) Math.round(measuredBox.height * grew));
            return;
        }
        // How far? Fit the snapshot at sizes near the last one, around the network's box. If it fits, that
        // size is the distance; if not (it has turned to show a new side), go by the network's box height.
        // Around the size the network's box says it's now (it may have changed a lot since the last picture: on the
        // Control Hub only a few pictures a second are tracked), give or take 15%.
        double expected = scale * Math.max(0.6, Math.min(1.6, found.height / lastHeight));
        double[] sizes = {expected / 1.15, expected / 1.07, expected, expected * 1.07, expected * 1.15};
        List<Match> matches = matchSizes(sizes, found.x + found.width / 2.0, found.y + found.height / 2.0, 0.25);
        Match best = bestOf(matches);
        fit = best == null ? 0 : best.fit;
        // Is that fit really on the object, at a believable size? It should be centred on the network's box, and
        // the two boxes should stay about the same size compared with each other (if the snapshot suddenly fits
        // much smaller or bigger, it's fitting a part of the object, or a bigger pattern round it).
        boolean onIt = best != null && Math.abs(best.box.x + best.box.width / 2.0 - (found.x + found.width / 2.0)) <= 0.25 * found.width + 3;
        double vsNetwork = onIt ? (double) best.box.height / found.height : 0;
        boolean believable = onIt && Math.abs(Math.log(vsNetwork / sizeVsNetwork)) <= Math.log(1.35);
        if (!onIt) {
            fit = 0; // it fitted beside the object: something else that looks a bit like it
        }
        // Where it is: the snapshot's box whenever it fits (steadier than the network's).
        box = fit >= 0.2 ? best.box : found;
        double byPoints = scaleFromPoints(found, 20, expected, 1.3);
        double unsureBy; // how far off this picture's size may be (as a fraction)
        if (byPoints > 0) {
            scale = byPoints;
            unsureBy = 0.04 * Math.sqrt(20.0 / Math.max(20, lastKept)); // (more keypoints agreeing: surer)
            fit = Math.max(fit, GOOD_FIT); // (it's matched for sure)
        } else if (believable && fit >= GOOD_FIT) {
            scale = between(matches, best);
            unsureBy = 0.05 * Math.max(1, 0.8 / fit); // (a weaker fit: less sure)
            if (fit >= 0.6 && ++ratioLearnt <= 10) {
                sizeVsNetwork = 0.8 * sizeVsNetwork + 0.2 * vsNetwork; // learnt just after it's (re)started, then held
            }
        } else {
            // (Its box is what we have: no outline or keypoints fit, it has turned or something is partly in front.)
            scale = expected;
            unsureBy = 0.15;
        }
        double measured = scale; // (new snapshots are labelled with this: the filter can lag a little)
        scale = smoothed(scale, unsureBy, floorSize(fit >= 0.2 && best != null ? best.box : found));
        lastHeight = found.height;
        measuredScale = scale;
        measuredHeight = Math.max(1, found.height);
        measuredBox = box;
        rememberPoints(found); // (the network's box: the points follow it)
        // Keep a snapshot at each new size (its details stay sharp at that size).
        if (fit >= 0.6 && found.width >= 30 && found.height >= 30 && snapshots.size() < MAX_SNAPSHOTS && clip(grow(found, 0.2)).equals(grow(found, 0.2))
                && (scale < snapshots.get(snapshots.size() - 1).scale / NEW_SNAPSHOT_RATIO
                    || scale > snapshots.get(0).scale * NEW_SNAPSHOT_RATIO)) {
            addSnapshot(best.box, measured);
        }
    }

    /** Points on the object (corners: Shi-Tomasi) to follow into the next picture. */
    private void rememberPoints(Rect where) {
        flowPoints.release();
        flowPoints = new MatOfPoint2f();
        Rect r = clip(where);
        if (r.width < 8 || r.height < 8) {
            return;
        }
        MatOfPoint corners = new MatOfPoint();
        Mat mask = Mat.zeros(gray.size(), CvType.CV_8UC1);
        Imgproc.rectangle(mask, r.tl(), r.br(), new Scalar(255), -1);
        Imgproc.goodFeaturesToTrack(gray, corners, 40, 0.01, Math.max(3, Math.min(r.width, r.height) / 10.0), mask);
        mask.release();
        flowPoints = new MatOfPoint2f(corners.toArray());
        corners.release();
        gray.copyTo(flowGray);
        flowBox = where.clone();
    }

    /**
     * Follows the remembered points into this picture (pyramidal Lucas-Kanade optical flow, OpenCV's), and moves and
     * resizes the box by how they moved: the middle of their moves, and how much further apart they got. False if too
     * few could be followed (then the network runs instead).
     */
    private boolean followByFlow(Rect found) {
        if (flowPoints.rows() < 8 || flowBox == null) {
            return false;
        }
        MatOfPoint2f moved = new MatOfPoint2f();
        MatOfByte ok = new MatOfByte();
        MatOfFloat error = new MatOfFloat();
        try {
            Video.calcOpticalFlowPyrLK(flowGray, gray, flowPoints, moved, ok, error, new Size(15, 15), 2);
            Point[] a = flowPoints.toArray();
            Point[] b = moved.toArray();
            byte[] good = ok.toArray();
            List<Point> from = new ArrayList<>();
            List<Point> to = new ArrayList<>();
            for (int i = 0; i < good.length; i++) {
                if (good[i] != 0) {
                    from.add(a[i]);
                    to.add(b[i]);
                }
            }
            if (from.size() < 8) {
                return false;
            }
            double[] dx = new double[from.size()];
            double[] dy = new double[from.size()];
            for (int i = 0; i < dx.length; i++) {
                dx[i] = to.get(i).x - from.get(i).x;
                dy[i] = to.get(i).y - from.get(i).y;
            }
            List<Double> spread = new ArrayList<>();
            for (int i = 0; i < from.size(); i++) {
                int j = (i + from.size() / 2) % from.size();
                double before = Math.hypot(from.get(i).x - from.get(j).x, from.get(i).y - from.get(j).y);
                if (before > 2) {
                    spread.add(Math.hypot(to.get(i).x - to.get(j).x, to.get(i).y - to.get(j).y) / before);
                }
            }
            double grew = spread.isEmpty() ? 1 : median(spread.stream().mapToDouble(Double::doubleValue).toArray());
            if (grew < 0.8 || grew > 1.25) {
                return false; // something odd: let the network look
            }
            double cx = flowBox.x + flowBox.width / 2.0 + median(dx);
            double cy = flowBox.y + flowBox.height / 2.0 + median(dy);
            double w = flowBox.width * grew;
            double h = flowBox.height * grew;
            found.x = (int) Math.round(cx - w / 2);
            found.y = (int) Math.round(cy - h / 2);
            found.width = (int) Math.round(w);
            found.height = (int) Math.round(h);
            flowPoints.release();
            flowPoints = new MatOfPoint2f(to.toArray(new Point[0]));
            gray.copyTo(flowGray);
            flowBox = found.clone();
            return found.width > 0 && found.height > 0;
        } finally {
            moved.release();
            ok.release();
            error.release();
        }
    }

    private static double median(double[] values) {
        double[] v = values.clone();
        java.util.Arrays.sort(v);
        return v[v.length / 2];
    }

    private void lose() {
        flowBox = null;
        box = null;
        lostFor = 1;
        candidate = null;
        guessX = lastCenterX;
        waitedInView = 0;
        // Where did it go? Out of the bottom (close up, low down), off a side it was heading for, or neither.
        wentTo = leavingBelow ? 2 : headingOut(lastCenterX, moveX);
    }

    // ===================== FINDING IT AGAIN =====================

    private void search() {
        lostFor++;
        // Keep guessing where it is: it moves with the picture as WallE turns, plus its own last movement.
        guessX += slide + moveX;
        moveX *= 0.85;
        if (wentTo == 0 && (guessX < 0.03 * frameWidth || guessX > 0.97 * frameWidth)) {
            wentTo = guessX < frameWidth / 2.0 ? -1 : 1;
        }
        if (isPerson || lostFor % 2 != 0) {
            return; // people are found again by the detector's looks; others every other picture (it's slow)
        }
        // It can only have got so much nearer or farther since it was lost: try those sizes, everywhere.
        double range = Math.min(3, 1.5 + 0.05 * lostFor);
        double[] sizes = new double[7];
        for (int i = 0; i < sizes.length; i++) {
            sizes[i] = Math.max(0.2, Math.min(2.5, scale * Math.pow(range, (i - 3) / 3.0)));
        }
        // Of the places that fit, prefer one about as big as when it was lost, and (at first) near where it was:
        // WallE stops when it loses it, so it's usually about as far and in about the same place. (A small copy
        // of the snapshot can fit something across the room, which would be a long way off.)
        Match best = null;
        double bestScore = 0;
        for (Match m : matchSizes(sizes, -1, -1, 0)) {
            double resized = Math.min(1, Math.abs(Math.log(m.scale / scale)) / Math.log(3));
            double moved = Math.min(1, Math.abs(toCamera(m.box).x + toCamera(m.box).width / 2.0 - guessX) / (frameWidth / 2.0));
            double score = m.fit - 0.25 * resized - 0.2 * moved * Math.max(0, 1 - lostFor / 50.0);
            if (score > bestScore) {
                bestScore = score;
                best = m;
            }
        }
        if (best == null || best.fit < FIND_FIT || bestScore < FIND_FIT - 0.15) {
            candidate = null;
            return;
        }
        // Seen twice in the same place: that's it.
        if (candidate != null && Math.hypot(best.box.x - candidate.x, best.box.y - candidate.y) < 0.8 * best.box.width + 15) {
            scale = best.scale;
            startTrackerAt(best.box, bgr);
        } else {
            candidate = best.box;
        }
    }

    /** -1 if it's at or heading out of the left of the picture, 1 the right, 0 neither. */
    private int headingOut(double centerX, double move) {
        double headingTo = centerX + 4 * move;
        if (headingTo < 0.1 * frameWidth || (centerX < 0.35 * frameWidth && move < -0.01 * frameWidth)) {
            return -1;
        }
        if (headingTo > 0.9 * frameWidth || (centerX > 0.65 * frameWidth && move > 0.01 * frameWidth)) {
            return 1;
        }
        return 0;
    }

    /** How far the whole picture slid sideways since the last one (the background: the object is blanked out). */
    private void measureSlide() {
        Imgproc.resize(gray, tiny, new Size(80, 60), 0, 0, Imgproc.INTER_AREA);
        tiny.convertTo(tiny, CvType.CV_32F);
        Core.subtract(tiny, Core.mean(tiny), tiny);
        Rect b = box;
        if (b != null) {
            double k = 80.0 / workWidth;
            Rect hide = new Rect((int) ((b.x - 0.15 * b.width) * k), (int) ((b.y - 0.15 * b.height) * k),
                    (int) Math.ceil(1.3 * b.width * k), (int) Math.ceil(1.3 * b.height * k));
            hide = intersect(hide, new Rect(0, 0, 80, 60));
            if (hide.area() > 0 && hide.area() < 0.85 * 80 * 60) {
                tiny.submat(hide).setTo(new Scalar(0));
            }
        }
        slide = lastTiny.empty() ? 0 : Imgproc.phaseCorrelate(lastTiny, tiny).x * frameWidth / 80.0;
        tiny.copyTo(lastTiny);
    }

    // ===================== PEOPLE =====================

    /** Is what you just set a person? Asked once, straight away (a person walking off changes shape fast). */
    private void checkForPersonNow(Rect start) {
        if (personDetector == null || cameraFrame == null) {
            return;
        }
        try {
            final Mat picture = cameraFrame;
            List<Rect> people = personThread.submit(() -> personDetector.findChecked(picture, CAMERA_GIVES_RGB, PersonDetector.MIN_SCORE)).get();
            for (Rect p : people) {
                if (PersonDetector.overlap(toWork(p), start) > 0.3) {
                    isPerson = true;
                    lastPerson = toWork(p);
                    theirClothes = PersonDetector.clothes(picture, CAMERA_GIVES_RGB, p);
                    if (setFromFloor) { // (measured to their toes: a person's distance is to the front of their body)
                        setCm += TOES_AHEAD_CM - BODY_HALF_DEPTH_CM;
                        lastDistanceCm = setCm;
                    }
                    startTrackerAt(lastPerson, bgr); // follow all of them, not just what the box snapped to
                    return;
                }
            }
        } catch (Exception e) {
            // the usual looks will decide
        }
    }

    /** Starts a look for people every few pictures, and uses each look's answer when it's ready. */
    private void lookForPeople() {
        if (personDetector == null) {
            return;
        }
        if (personLook != null && personLook.isDone()) {
            List<Rect> people = new ArrayList<>();
            double[] poseCm = new double[0];
            double[] feetRow = new double[0];
            float[][] clothes = new float[0][];
            try {
                Look look = personLook.get();
                for (Rect p : look.people) {
                    people.add(toWork(p));
                }
                poseCm = look.poseCm;
                feetRow = look.feetRow;
                clothes = look.clothes;
            } catch (Exception e) {
                people.clear(); // a failed look just doesn't count
            }
            personLook = null;
            if (!ignoreLook) {
                usePeople(people, poseCm, feetRow, clothes);
            }
            ignoreLook = false;
            lookPicture.release();
        }
        int every = isPerson ? PERSON_FOLLOW_CHECK_EVERY : PERSON_CHECK_EVERY;
        if (personLook == null && ++sinceLook >= every) {
            sinceLook = 0;
            lookPicture = cameraFrame.clone();
            lookedAt = box == null ? null : box.clone();
            final Mat picture = lookPicture;
            final double minScore = isPerson ? PersonDetector.FOLLOW_SCORE : PersonDetector.MIN_SCORE;
            final boolean measure = isPerson; // following a person: also measure each one's distance from their pose
            final double focal = (frameWidth / 2.0) / Math.tan(Math.toRadians(CAMERA_FOV_DEG) / 2);
            final float[] wanted = theirClothes == null ? null : theirClothes.clone();
            final Rect near = lastPerson == null ? null : toCamera(box != null ? box : lastPerson);
            personLook = personThread.submit(() -> {
                // (Following a person, each is measured by their pose anyway; otherwise each is checked by it: the
                // detector can mistake a wall or a coat for a person.)
                List<Rect> found = measure ? personDetector.find(picture, CAMERA_GIVES_RGB, minScore)
                        : personDetector.findChecked(picture, CAMERA_GIVES_RGB, minScore);
                double[] cm = new double[found.size()];
                double[] feetRow = new double[found.size()];
                float[][] clothes = new float[found.size()][];
                for (int i = 0; i < cm.length; i++) {
                    clothes[i] = PersonDetector.clothes(picture, CAMERA_GIVES_RGB, found.get(i));
                }
                // Their pose is measured only on whoever is most likely them (it's the slow part of a look).
                int likeliest = measure ? likeliest(found, clothes, wanted, near) : -1;
                for (int i = 0; i < cm.length; i++) {
                    double[] reading = i == likeliest ? personDetector.poseReading(picture, CAMERA_GIVES_RGB, found.get(i), focal) : new double[] {-1, -1};
                    cm[i] = reading[0];
                    feetRow[i] = reading[0] > 0 ? reading[1] : -1;
                }
                return new Look(found, cm, feetRow, clothes);
            });
        }
    }

    /** Which of these people is most likely them: their clothes alike, and near where they were. -1 if none. */
    private static int likeliest(List<Rect> people, float[][] clothes, float[] wanted, Rect near) {
        int best = -1;
        double bestScore = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < people.size(); i++) {
            double score = likeness(people.get(i), clothes[i], wanted, near);
            if (score > bestScore) {
                bestScore = score;
                best = i;
            }
        }
        return best;
    }

    /** How likely this person is them: how alike their clothes are, less a little for how far from where they were. */
    private static double likeness(Rect p, float[] clothes, float[] wanted, Rect near) {
        double alike = PersonDetector.sameClothes(wanted, clothes);
        double score = alike < 0 ? 0.7 : alike;
        if (near != null) {
            double away = Math.abs(p.x + p.width / 2.0 - (near.x + near.width / 2.0)) / Math.max(p.width, near.width);
            score -= 0.2 * Math.min(3, away);
        }
        return score;
    }

    /**
     * What a look found: the people (camera pixels), each one's distance from their pose (cm, -1 if unknown), and the
     * row their heels and toes are on (camera pixels, -1 if not in view).
     */
    private static class Look {
        final List<Rect> people;
        final double[] poseCm;
        final double[] feetRow;
        final float[][] clothes;

        Look(List<Rect> people, double[] poseCm, double[] feetRow, float[][] clothes) {
            this.people = people;
            this.poseCm = poseCm;
            this.feetRow = feetRow;
            this.clothes = clothes;
        }
    }

    private void usePeople(List<Rect> people, double[] poseCm, double[] feetRow, float[][] clothes) {
        if (!isPerson) {
            if (lookedAt == null) {
                return;
            }
            boolean onIt = false;
            boolean overIt = false;
            Rect same = null; // a person that what it's following is part of
            float[] sameClothes = null;
            for (int i = 0; i < people.size(); i++) {
                Rect p = people.get(i);
                onIt |= PersonDetector.overlap(p, lookedAt) > 0.3;
                overIt |= intersect(p, lookedAt).area() > 0.6 * lookedAt.area();
                // (It's inside them, centred on them, and still looks as it did: it's part of them. Someone standing in
                // front of it would hide it instead.)
                boolean inside = intersect(p, lookedAt).area() > 0.7 * lookedAt.area();
                boolean centred = Math.abs(p.x + p.width / 2.0 - (lookedAt.x + lookedAt.width / 2.0)) < 0.25 * p.width;
                if (inside && centred && fit >= 0.35) {
                    same = p;
                    sameClothes = i < clothes.length ? clothes[i] : null;
                }
            }
            // Set close up, a person can't be told from their hips and legs alone: once they step back, a few looks
            // in a row finding a person just where it is, and the same shape, show it was one all along.
            sameInARow = same != null ? sameInARow + 1 : 0;
            if (++looksSinceSet <= 4 || (sameInARow >= 3 && looksSinceSet <= LATE_PERSON_LOOKS)) {
                personHits += onIt ? 1 : 0;
                isPerson = personHits >= 2 || sameInARow >= 3;
                if (isPerson && same != null) {
                    lastPerson = same;
                    theirClothes = sameClothes;
                    startTrackerAt(same, bgr); // follow all of them
                } else if (isPerson && lastPerson == null) {
                    lastPerson = lookedAt.clone();
                }
            } else {
                personOver = overIt;
                if (overIt && fit < 0.35 && box != null) {
                    lose(); // a person is standing over it and it no longer fits: they're in front of it
                    wentTo = 0;
                }
            }
            return;
        }
        // Following a person: which of these is them? Like the laptop app, the detector finds them afresh each look;
        // their clothes tell them from anyone else (someone walking past, or in front of them), and find them again
        // anywhere in the picture once they're lost. About as big as they were (allowing more the longer they've
        // been lost), and near where they were (anywhere if their clothes match surely, or after a while).
        Rect them = null;
        double themPoseCm = -1;
        double themFeetRow = -1;
        float[] themClothes = null;
        double themAlike = -1;
        double bestScore = Double.NEGATIVE_INFINITY;
        double grow = 1 + Math.min(1.5, 0.04 * lostFor);
        Rect near = box != null ? box : lastPerson;
        for (int i = 0; i < people.size(); i++) {
            Rect p = people.get(i);
            float[] c = i < clothes.length ? clothes[i] : null;
            double alike = PersonDetector.sameClothes(theirClothes, c);
            double bigger = Math.max((double) p.height / lastPerson.height, (double) p.width / lastPerson.width);
            double away = Math.abs(p.x + p.width / 2.0 - (near.x + near.width / 2.0)) / Math.max(p.width, near.width);
            boolean sized = bigger > 0.5 / grow && bigger < 2 * grow;
            boolean placed = away < 1.2 || lostFor > 10 || alike >= SURE_CLOTHES;
            // (Clothes that don't match: someone else. Unless they're the only one, just where they were: the light
            // can change how their clothes look.)
            boolean dressed = alike < 0 || alike >= SAME_CLOTHES || (people.size() == 1 && box != null && away < 0.5);
            if (sized && placed && dressed) {
                double score = likeness(p, c, theirClothes, near);
                if (score > bestScore) {
                    bestScore = score;
                    them = p;
                    themPoseCm = i < poseCm.length ? poseCm[i] : -1;
                    themFeetRow = i < feetRow.length && feetRow[i] > 0 ? feetRow[i] * toWork : -1;
                    themClothes = c;
                    themAlike = alike;
                }
            }
        }
        if (them == null) {
            for (int i = 0; i < people.size() && box != null && !hidden; i++) {
                // Someone who isn't them over where they are: in front of them.
                float[] c = i < clothes.length ? clothes[i] : null;
                double alike = PersonDetector.sameClothes(theirClothes, c);
                if (alike >= 0 && alike < SAME_CLOTHES && PersonDetector.overlap(people.get(i), box) > 0.3) {
                    hidden = true;
                    box = lastPerson.clone();
                }
            }
            if (!hidden && box != null && !people.isEmpty() && ++personMisses >= 3) {
                lose(); // three looks in a row with people, but not them: the network slid onto someone else
            }
            return;
        }
        sinceThem = 0;
        hidden = false;
        // Learn their clothes as they turn and the light changes: only when surely them, with no one else overlapping.
        boolean alone = true;
        for (Rect p : people) {
            alone &= p == them || PersonDetector.overlap(p, them) < 0.05;
        }
        if (themClothes != null && alone && (theirClothes == null || themAlike >= SURE_CLOTHES)) {
            if (theirClothes == null) {
                theirClothes = themClothes.clone();
            } else {
                for (int k = 0; k < theirClothes.length; k++) {
                    theirClothes[k] = 0.9f * theirClothes[k] + 0.1f * themClothes[k];
                }
            }
        }
        personMisses = 0;
        // The look was of a picture from a moment ago: they may have moved since. The network has followed them
        // meanwhile: how much its box grew (and moved) since then carries the look's answer up to now.
        double since = 1;
        if (box != null && lookedAt != null && box.height > 0 && lookedAt.height > 0) {
            since = Math.max(0.8, Math.min(1.25, (double) lookedAt.height / box.height));
            double g = 1 / since;
            double cx = them.x + them.width / 2.0 + (box.x + box.width / 2.0) - (lookedAt.x + lookedAt.width / 2.0);
            double cy = them.y + them.height / 2.0 + (box.y + box.height / 2.0) - (lookedAt.y + lookedAt.height / 2.0);
            them = new Rect((int) Math.round(cx - them.width * g / 2), (int) Math.round(cy - them.height * g / 2),
                    (int) Math.round(them.width * g), (int) Math.round(them.height * g));
        }
        double nowPoseCm = themPoseCm > 0 ? themPoseCm * since : -1;
        boolean pointsFresh = sincePoints <= 4; // (their keypoints measured them a moment ago: see follow())
        // Where their heels and toes meet the floor (a body's size doesn't come into it: just the camera's height).
        double feetCm = themFeetRow > 0 ? floorDistance(themFeetRow) : -1;
        // The pose model sometimes guesses feet that are really out of view: the feet only count if their pose
        // roughly agrees (or, without a pose, if they're well inside the picture).
        boolean nearBottom = feetCm > 0 && feetCm < floorDistance(0.94 * workHeight);
        if (feetCm > 0 && (themPoseCm > 0 ? Math.abs(Math.log((feetCm + TOES_AHEAD_CM) / (themPoseCm * poseFactor))) > Math.log(1.2)
                : nearBottom)) {
            feetCm = -1;
        }
        double nowFeetCm = feetCm > 0 ? feetCm * since : -1;
        if (!(pointsFresh && nowFeetCm <= 0 && nowPoseCm <= 0)) {
            // (Their keypoints measured them a moment ago: their pose counts for half, against them.)
            // (Head and feet both out of the picture, their pose is only a rough guess: it counts for less.)
            boolean onlyMiddle = them.y <= 0.02 * workHeight && them.y + them.height >= 0.98 * workHeight;
            lastDistanceCm = personDistance(them, lastPerson, lastDistanceCm, nowPoseCm, nowFeetCm,
                    nowFeetCm <= 0 && (pointsFresh || onlyMiddle) ? 0.5 : 0.15);
        }
        scale = setCm / lastDistanceCm;
        lastPerson = them;
        if (nowFeetCm > 0) {
            maybeSnapshotPerson(them); // (their feet measured them: a snapshot at a known distance)
        }
        Rect inView = clip(them);
        if (inView.width >= 8 && inView.height >= 8) {
            startTrackerAt(them, bgr); // follow all of them, and find them again if lost
        }
    }

    /**
     * A person's distance (cm). From their pose (poseCm, see PersonDetector.poseDistanceCm), and where their feet meet
     * the floor if they're in view. Without a pose, from the detector's box: their feet in view: where they meet the
     * floor, whatever their pose. Feet and head both cut off: they're close; if they got wider than when we were last
     * sure, they're that much nearer; and they're nearer than the floor at the bottom of the picture. Head in view but not feet: crouching, or
     * standing just inside where the floor leaves the picture; if they got shorter, keep the last distance.
     */
    private double personDistance(Rect now, Rect before, double beforeCm, double poseCm, double feetCm, double keep) {
        double cm = beforeCm;
        boolean feet = now.y + now.height < 0.94 * workHeight;
        boolean headCut = now.y <= 0.03 * workHeight;
        // Where their toes meet the floor (from the pose's heels and toes, or else the bottom of the detector's box).
        double toes = feetCm > 0 ? feetCm : feet ? floorDistance(now.y + now.height) : -1;
        double byFeet = toes > 0 ? toes + TOES_AHEAD_CM - BODY_HALF_DEPTH_CM : -1; // to the front of their body
        if (poseCm > 0 && feetCm > 0) {
            // Both: how far their pose says (to their hips), compared with the floor, is how much bigger or smaller
            // than an average body they are. Learnt bit by bit, it corrects their pose when their feet are out of view.
            double ratio = (feetCm + TOES_AHEAD_CM) / poseCm;
            if (Math.abs(Math.log(ratio)) < Math.log(1.25)) {
                poseFactor = Math.max(0.8, Math.min(1.25, Math.exp(0.7 * Math.log(poseFactor) + 0.3 * Math.log(ratio))));
            }
        }
        if (poseCm > 0) {
            poseCm = poseCm * poseFactor - BODY_HALF_DEPTH_CM; // (from their hips to the front of their body)
        }
        boolean sidesInView = now.x > 0.04 * workWidth && now.x + now.width < 0.96 * workWidth;
        if (poseCm > 0 || byFeet > 0) {
            // (keep: a little of the last distance, steadier, without lagging behind someone walking)
            // (Their feet, when in view, are the surer: the floor's distance only depends on the camera's height.)
            cm = poseCm > 0 && byFeet > 0 ? keep * beforeCm + (1 - keep) * (FEET_WEIGHT * byFeet + (1 - FEET_WEIGHT) * poseCm)
                    : keep * beforeCm + (1 - keep) * (poseCm > 0 ? poseCm : byFeet);
            boolean onlyMiddle = now.y <= 0.02 * workHeight && now.y + now.height >= 0.98 * workHeight;
            if (sidesInView && (byFeet > 0 || !onlyMiddle)) { // how wide they were at a distance we're sure of
                sureWidth = now.width;
                sureWidthCm = cm;
            }
        } else if (feet) {
            cm = byFeet > 0 ? 0.3 * beforeCm + 0.7 * byFeet : beforeCm;
        } else if (headCut) {
            // Wider than when we were last sure of their distance: they've come nearer, by as much. (Not narrower:
            // someone turning round gets narrower without moving.)
            if (sureWidth > 0 && sidesInView && now.width > sureWidth) {
                cm = sureWidthCm * sureWidth / now.width;
            }
            double floorAtBottom = floorDistance(workHeight);
            if (floorAtBottom > 0) {
                cm = Math.min(cm, 0.95 * floorAtBottom); // (a little inside it, so WallE backs off until it can see their feet)
            }
        } else if (now.height >= 0.85 * before.height) {
            double atBottom = floorDistance(Math.min(workHeight, now.y + now.height));
            cm = atBottom > 0 ? 0.3 * beforeCm + 0.7 * (atBottom + TOES_AHEAD_CM - BODY_HALF_DEPTH_CM) : beforeCm;
        }
        double most = 40 + 0.3 * beforeCm; // a person and WallE can only close or open the gap so fast
        return Math.max(20, Math.max(beforeCm - most, Math.min(beforeCm + most, cm)));
    }

    // ===================== THE FLOOR =====================

    /** How far away a thing standing on the floor is (cm), from its box's bottom; -1 if that's not clearly in view. */
    private double bottomOnFloorCm(Rect r) {
        int bottom = r.y + r.height;
        return bottom < 0.92 * workHeight ? floorDistance(bottom) : -1;
    }

    /**
     * How far away (cm) the floor is at this row of the work picture, from the camera's height (it looks
     * straight ahead); -1 if it can't be measured: at, above, or too close to the horizon.
     */
    private double floorDistance(double row) {
        if (CAMERA_HEIGHT_CM <= 0) {
            return -1;
        }
        double focal = (workWidth / 2.0) / Math.tan(Math.toRadians(CAMERA_FOV_DEG) / 2);
        double below = Math.atan((row - workHeight / 2.0) / focal);
        return below < Math.toRadians(4) ? -1 : CAMERA_HEIGHT_CM / Math.tan(below);
    }

    // ===================== MATCHING THE SNAPSHOT =====================

    /**
     * The snapshot's edges fitted at each size: anywhere (cx < 0), or near (cx, cy) give or take `slack` of
     * its size. Its edges are compared with the picture's, the object's own counting fully, the background's half.
     */
    private List<Match> matchSizes(double[] sizes, double cx, double cy, double slack) {
        if (!edgesReady) {
            findEdges(gray, edges);
            padX = workWidth / 3;
            padY = workHeight / 3;
            Core.copyMakeBorder(edges, padded, padY, padY, padX, padX, Core.BORDER_CONSTANT, new Scalar(0));
            edgesReady = true;
        }
        List<Match> matches = new ArrayList<>();
        for (double size : sizes) {
            Snapshot shot = snapshots.get(0);
            for (Snapshot s : snapshots) { // the one taken closest to this size: sharpest
                if (Math.abs(Math.log(s.scale / size)) < Math.abs(Math.log(shot.scale / size))) {
                    shot = s;
                }
            }
            double rel = size / shot.scale;
            int tw = (int) Math.round(shot.picture.cols() * rel);
            int th = (int) Math.round(shot.picture.rows() * rel);
            double ox = shot.object.x * rel;
            double oy = shot.object.y * rel;
            double ow = shot.object.width * rel;
            double oh = shot.object.height * rel;
            if (tw < 6 || th < 6 || tw >= padded.cols() || th >= padded.rows()) {
                continue;
            }
            Rect region = new Rect(0, 0, padded.cols(), padded.rows());
            if (cx >= 0) {
                int x0 = (int) Math.round(cx - ow / 2 - slack * ow - ox) + padX;
                int y0 = (int) Math.round(cy - oh / 2 - slack * oh - oy) + padY;
                region = intersect(new Rect(x0, y0, (int) Math.round(2 * slack * ow) + tw, (int) Math.round(2 * slack * oh) + th), region);
                if (region.width < tw || region.height < th) {
                    continue;
                }
            }
            Imgproc.resize(shot.picture, template, new Size(tw, th), 0, 0, rel < 1 ? Imgproc.INTER_AREA : Imgproc.INTER_LINEAR);
            findEdges(template, template);
            Imgproc.resize(shot.objectOnly, weights, new Size(tw, th), 0, 0, Imgproc.INTER_LINEAR);
            Core.multiply(template, weights, template);
            Imgproc.matchTemplate(padded.submat(region), template, result, Imgproc.TM_CCOEFF_NORMED);
            Core.MinMaxLocResult m = Core.minMaxLoc(result);
            Rect object = new Rect((int) Math.round(region.x + m.maxLoc.x - padX + ox),
                    (int) Math.round(region.y + m.maxLoc.y - padY + oy), (int) Math.round(ow), (int) Math.round(oh));
            if (clip(object).area() >= 0.4 * object.area()) {
                matches.add(new Match(object, size, Math.max(0, m.maxVal)));
            }
        }
        return matches;
    }

    /**
     * The sizes tried are 7% apart, which would make the distance jump in 4 cm steps at 60 cm (and WallE never
     * settle). So: the size between them where the fit would peak (a parabola through the best and its neighbours).
     */
    private static double between(List<Match> matches, Match best) {
        int i = matches.indexOf(best);
        if (i <= 0 || i >= matches.size() - 1) {
            return best.scale;
        }
        double a = matches.get(i - 1).fit, b = best.fit, c = matches.get(i + 1).fit;
        double bend = a - 2 * b + c;
        if (bend >= 0) {
            return best.scale;
        }
        double shift = Math.max(-0.5, Math.min(0.5, 0.5 * (a - c) / bend)); // -0.5..0.5 of a step
        double step = shift > 0 ? matches.get(i + 1).scale / best.scale : best.scale / matches.get(i - 1).scale;
        return best.scale * Math.pow(step, shift);
    }

    private Feature2D detector;
    private BFMatcher matcher;

    private Feature2D features() {
        if (detector == null) {
            detector = SIFT.create();
            matcher = BFMatcher.create(Core.NORM_L2, false);
        }
        return detector;
    }

    /**
     * Its size from keypoints (OpenCV's SIFT): the snapshot's keypoints are matched to those in the network's box
     * (Lowe's ratio test), and RANSAC fits a move + turn + resize between them; the resize is how much bigger it
     * looks. Taken from the snapshot nearest its size. 0 if too few match (a small or plain object).
     */
    /**
     * A snapshot of the person (as for an object), when they're at a new size (nearer or further than any snapshot):
     * close up, their clothes' keypoints matched to it say how far they are.
     */
    private void maybeSnapshotPerson(Rect them) {
        double size = setCm / lastDistanceCm;
        if (snapshots.size() >= MAX_SNAPSHOTS || nearestSnapshot(size) < Math.log(NEW_SNAPSHOT_RATIO)) {
            return;
        }
        Rect visible = clip(them);
        if (visible.width >= 30 && visible.height >= 30) {
            addSnapshot(visible, size);
        }
    }

    /** How far (log of the ratio) the snapshot nearest this size is from it; infinite if there are none. */
    private double nearestSnapshot(double size) {
        double best = Double.POSITIVE_INFINITY;
        for (Snapshot s : snapshots) {
            best = Math.min(best, Math.abs(Math.log(s.scale / size)));
        }
        return best;
    }

    private double scaleFromPoints(Rect found, int need, double expected, double within) {
        Snapshot shot = snapshots.get(0);
        for (Snapshot s : snapshots) {
            if (Math.abs(Math.log(s.scale / expected)) < Math.abs(Math.log(shot.scale / expected))) {
                shot = s;
            }
        }
        if (shot.descriptors.rows() < 8) {
            return 0;
        }
        Rect area = clip(grow(found, 0.3));
        if (area.width < 16 || area.height < 16) {
            return 0;
        }
        MatOfKeyPoint here = new MatOfKeyPoint();
        Mat described = new Mat();
        List<MatOfDMatch> pairs = new ArrayList<>();
        try {
            features().detectAndCompute(gray.submat(area), new Mat(), here, described);
            if (described.rows() < 8) {
                return 0;
            }
            matcher.knnMatch(shot.descriptors, described, pairs, 2);
            KeyPoint[] a = shot.points.toArray();
            KeyPoint[] b = here.toArray();
            List<Point> from = new ArrayList<>();
            List<Point> to = new ArrayList<>();
            for (MatOfDMatch p : pairs) {
                DMatch[] m = p.toArray();
                if (m.length == 2 && m[0].distance < 0.75 * m[1].distance) {
                    from.add(a[m[0].queryIdx].pt);
                    to.add(b[m[0].trainIdx].pt);
                }
            }
            if (from.size() < 8) {
                return 0;
            }
            MatOfPoint2f f = new MatOfPoint2f(from.toArray(new Point[0]));
            MatOfPoint2f t = new MatOfPoint2f(to.toArray(new Point[0]));
            Mat inliers = new Mat();
            Mat move = Calib3d.estimateAffinePartial2D(f, t, inliers, Calib3d.RANSAC, 3);
            int kept = Core.countNonZero(inliers);
            lastKept = kept;
            if (move.empty() || kept < need || kept < 0.3 * from.size()) {
                return 0;
            }
            double resize = Math.hypot(move.get(0, 0)[0], move.get(1, 0)[0]);
            double size = shot.scale * resize;
            return Math.abs(Math.log(size / expected)) < Math.log(within) ? size : 0; // (that far from the box's size: a mismatch)
        } finally {
            here.release();
            described.release();
            for (MatOfDMatch p : pairs) {
                p.release();
            }
        }
    }

    private int lastKept;                    // keypoints that agreed in the last SIFT size measurement
    private KalmanFilter smoother;

    /**
     * Combines this picture's size measurement with the last ones (a Kalman filter, OpenCV's): the steadier and more
     * exact, the more it counts. It follows how fast the size is changing, so it doesn't lag behind. Also uses the
     * size the floor gives (floorSize > 0), a measurement of its own.
     */
    private double smoothed(double size, double unsureBy, double floorSize) {
        if (smoother == null) {
            smoother = new KalmanFilter(2, 1, 0, CvType.CV_64F);
            smoother.set_transitionMatrix(new Mat(2, 2, CvType.CV_64F) {{ put(0, 0, 1, 1, 0, 1); }});
            smoother.set_measurementMatrix(new Mat(1, 2, CvType.CV_64F) {{ put(0, 0, 1, 0); }});
            smoother.set_processNoiseCov(new Mat(2, 2, CvType.CV_64F) {{ put(0, 0, 1e-4, 0, 0, 4e-4); }});
            smoother.set_statePost(new Mat(2, 1, CvType.CV_64F) {{ put(0, 0, Math.log(size), 0); }});
            smoother.set_errorCovPost(new Mat(2, 2, CvType.CV_64F) {{ put(0, 0, 1e-3, 0, 0, 1e-3); }});
            return size;
        }
        smoother.predict();
        correct(Math.log(size), unsureBy);
        if (floorSize > 0) {
            correct(Math.log(floorSize), FLOOR_UNSURE);
        }
        return Math.exp(smoother.get_statePost().get(0, 0)[0]);
    }

    private static final double FLOOR_UNSURE = 0.06;

    private void correct(double logSize, double unsureBy) {
        Mat m = new Mat(1, 1, CvType.CV_64F);
        m.put(0, 0, logSize);
        Mat r = new Mat(1, 1, CvType.CV_64F);
        r.put(0, 0, unsureBy * unsureBy);
        smoother.set_measurementNoiseCov(r);
        smoother.correct(m);
        m.release();
        r.release();
    }

    /** Its size from where it meets the floor (only for objects set from the floor, bottom in view); -1 if not. */
    private double floorSize(Rect r) {
        if (!setFromFloor || r.y + r.height >= 0.92 * workHeight) {
            return -1;
        }
        double cm = floorDistance(r.y + r.height);
        return cm > 0 ? setCm / cm : -1;
    }

    private static Match bestOf(List<Match> matches) {
        Match best = null;
        for (Match m : matches) {
            if (best == null || m.fit > best.fit) {
                best = m;
            }
        }
        return best;
    }

    private void addSnapshot(Rect object, double size) {
        Rect visible = clip(object);
        if (visible.width < 6 || visible.height < 6) {
            return;
        }
        Rect area = clip(grow(visible, 0.2));
        Rect inside = new Rect(visible.x - area.x, visible.y - area.y, visible.width, visible.height);
        Snapshot shot = new Snapshot(gray.submat(area).clone(), objectOnly(area, inside), inside, size);
        // Keypoints only on the object itself (its cut-out), not the background round it or seen through it.
        Mat onObject = new Mat();
        Imgproc.threshold(shot.objectOnly, onObject, 0.75, 255, Imgproc.THRESH_BINARY);
        onObject.convertTo(onObject, CvType.CV_8UC1);
        features().detectAndCompute(shot.picture, onObject, shot.points, shot.descriptors);
        onObject.release();
        snapshots.add(shot);
        snapshots.sort((p, q) -> Double.compare(q.scale, p.scale));
    }

    /**
     * Which part of this area is the object: 1 on it and a few pixels round its outline, 0.5 on the background
     * (what's round it helps tell it apart, but mustn't decide its size: floor tiles look the same at any size).
     * The object is cut out with GrabCut, plus the ellipse that fills its box (GrabCut misses plain faces).
     */
    private Mat objectOnly(Rect area, Rect object) {
        Mat mask = Mat.zeros(area.height, area.width, CvType.CV_8UC1);
        Mat part = bgr.submat(area).clone();
        Mat cut = new Mat();
        Mat bgModel = new Mat();
        Mat fgModel = new Mat();
        try {
            Rect inArea = intersect(object, new Rect(1, 1, area.width - 2, area.height - 2));
            if (inArea.width >= 6 && inArea.height >= 6) {
                Core.setRNGSeed(1); // (GrabCut starts from random guesses: the same picture always gives the same cut)
                Imgproc.grabCut(part, cut, inArea, bgModel, fgModel, 2, Imgproc.GC_INIT_WITH_RECT);
                Mat ones = new Mat(cut.size(), cut.type(), new Scalar(1));
                Core.bitwise_and(cut, ones, cut); // "object" and "probably object" (1 and 3)
                ones.release();
                Core.multiply(cut, new Scalar(255), mask);
            }
        } catch (RuntimeException e) {
            mask.setTo(new Scalar(0)); // just the ellipse, then
        } finally {
            part.release();
            cut.release();
            bgModel.release();
            fgModel.release();
        }
        Imgproc.ellipse(mask, new Point(object.x + object.width / 2.0, object.y + object.height / 2.0),
                new Size(object.width / 2.0, object.height / 2.0), 0, 0, 360, new Scalar(255), -1);
        int round = Math.max(2, Math.min(area.width, area.height) / 25);
        Imgproc.dilate(mask, mask, Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, new Size(2 * round + 1, 2 * round + 1)));
        Imgproc.GaussianBlur(mask, mask, new Size(2 * round + 1, 2 * round + 1), 0);
        mask.convertTo(mask, CvType.CV_32F, 0.5 / 255.0, 0.5);
        return mask;
    }

    /** Snap a rough box to the object inside it (GrabCut); the box as it was if that doesn't work. */
    private Rect snapToObject(Rect aim) {
        Rect area = clip(grow(aim, 0.6));
        if (aim.width < 10 || aim.height < 10 || area.width <= aim.width || area.height <= aim.height) {
            return aim;
        }
        Mat part = bgr.submat(area).clone();
        Mat cut = new Mat();
        Mat bgModel = new Mat();
        Mat fgModel = new Mat();
        try {
            Rect guess = clip(grow(aim, 0.15));
            Rect inArea = intersect(new Rect(guess.x - area.x, guess.y - area.y, guess.width, guess.height),
                    new Rect(2, 2, area.width - 4, area.height - 4));
            Core.setRNGSeed(1);
            Imgproc.grabCut(part, cut, inArea, bgModel, fgModel, 3, Imgproc.GC_INIT_WITH_RECT);
            Mat ones = new Mat(cut.size(), cut.type(), new Scalar(1));
            Core.bitwise_and(cut, ones, cut);
            ones.release();
            // The biggest connected piece (not stray bits of shadow or background round it).
            Core.multiply(cut, new Scalar(255), cut);
            List<MatOfPoint> blobs = new ArrayList<>();
            Mat hierarchy = new Mat();
            Imgproc.findContours(cut, blobs, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE);
            hierarchy.release();
            Rect object = null;
            double biggest = 0;
            for (MatOfPoint b : blobs) {
                if (Imgproc.contourArea(b) > biggest) {
                    biggest = Imgproc.contourArea(b);
                    object = Imgproc.boundingRect(b);
                }
            }
            if (object == null) {
                return aim;
            }
            for (MatOfPoint b : blobs) {
                b.release();
            }
            object = new Rect(area.x + object.x, area.y + object.y, object.width, object.height);
            double share = object.area() / aim.area();
            // (A rough aim is never out by half its width or height: then it's cut out just a part, like the top.)
            boolean onlyPart = object.width < 0.5 * aim.width || object.height < 0.5 * aim.height;
            return onlyPart || share > 1.6 || object.width < 6 || object.height < 6 ? aim : object;
        } catch (RuntimeException e) {
            return aim;
        } finally {
            part.release();
            cut.release();
            bgModel.release();
            fgModel.release();
        }
    }

    // ===================== THE RESULT =====================

    private Target makeTarget() {
        Rect b = box;
        double f = (frameWidth / 2.0) / Math.tan(Math.toRadians(CAMERA_FOV_DEG) / 2); // focal length, camera pixels
        if (b != null) {
            Rect cam = toCamera(b);
            double centerX = cam.x + cam.width / 2.0;
            moveX = lostFor == 0 && latest.seen ? 0.7 * moveX + 0.3 * (centerX - lastCenterX) : 0;
            lastCenterX = centerX;
            if (!isPerson) {
                lastDistanceCm = setCm / scale; // half the size = twice as far
            }
            leavingBelow = !isPerson && cam.y + cam.height >= 0.97 * frameHeight && cam.y > 0.55 * frameHeight;
            fillsPicture = !isPerson && ((cam.x <= 0.02 * frameWidth && cam.x + cam.width >= 0.98 * frameWidth)
                    || (cam.y <= 0.02 * frameHeight && cam.y + cam.height >= 0.98 * frameHeight));
        } else {
            leavingBelow = false;
            fillsPicture = false;
        }
        // Something dead ahead of the robot's centre appears this far right of the middle (left-eye camera).
        double ahead = frameWidth / 2.0 + f * CAMERA_LEFT_OF_CENTER_CM / Math.max(lastDistanceCm, 10);
        return new Target(b != null, lastCenterX, lastDistanceCm, frameWidth, ahead, known, b != null ? (isPerson ? 1 : fit) : 0,
                isPerson, b != null || !known ? 0 : whereItWent());
    }

    /**
     * Lost: where it went, for WallE to turn that way. Once our guess says it's back in the middle of the picture,
     * 0 (stop turning, or WallE swings past it); if it still isn't found after a moment, the guess was off: carry on.
     */
    private int whereItWent() {
        if (wentTo == 0 || wentTo == 2) {
            return wentTo;
        }
        if (guessX > 0.25 * frameWidth && guessX < 0.75 * frameWidth && waitedInView < 12) {
            waitedInView++;
            return 0;
        }
        return wentTo;
    }

    // ===================== SMALL HELPERS =====================

    private static void findEdges(Mat grey, Mat out) {
        Mat dx = new Mat();
        Mat dy = new Mat();
        Imgproc.Sobel(grey, dx, CvType.CV_32F, 1, 0, 3);
        Imgproc.Sobel(grey, dy, CvType.CV_32F, 0, 1, 3);
        Core.magnitude(dx, dy, out);
        Imgproc.GaussianBlur(out, out, new Size(3, 3), 0);
        dx.release();
        dy.release();
    }

    private Rect toWork(Rect r) {
        return new Rect((int) Math.round(r.x * toWork), (int) Math.round(r.y * toWork),
                (int) Math.round(r.width * toWork), (int) Math.round(r.height * toWork));
    }

    private Rect toCamera(Rect r) {
        return new Rect((int) Math.round(r.x / toWork), (int) Math.round(r.y / toWork),
                (int) Math.round(r.width / toWork), (int) Math.round(r.height / toWork));
    }

    private static Rect grow(Rect r, double fraction) {
        int dx = (int) Math.round(r.width * fraction / 2);
        int dy = (int) Math.round(r.height * fraction / 2);
        return new Rect(r.x - dx, r.y - dy, r.width + 2 * dx, r.height + 2 * dy);
    }

    private Rect clip(Rect r) {
        return intersect(r, new Rect(0, 0, workWidth, workHeight));
    }

    private static Rect intersect(Rect a, Rect b) {
        int x1 = Math.max(a.x, b.x);
        int y1 = Math.max(a.y, b.y);
        int x2 = Math.min(a.x + a.width, b.x + b.width);
        int y2 = Math.min(a.y + a.height, b.y + b.height);
        return new Rect(x1, y1, Math.max(0, x2 - x1), Math.max(0, y2 - y1));
    }

    // ===================== DRAWING ON THE DRIVER STATION VIEW =====================

    @Override
    public void onDrawFrame(Canvas canvas, int onscreenWidth, int onscreenHeight,
                            float scaleBmpPxToCanvasPx, float scaleCanvasDensity, Object userContext) {
        if (textPaint == null) {
            aimPaint = outline(Color.YELLOW);
            boxPaint = outline(Color.GREEN);
            textPaint = new Paint();
            textPaint.setColor(Color.WHITE);
            textPaint.setAntiAlias(true);
            textPaint.setShadowLayer(4, 0, 0, Color.BLACK);
        }
        float s = scaleBmpPxToCanvasPx;
        textPaint.setTextSize(22 * scaleCanvasDensity);
        if (aimVisible) {
            Rect aim = aimBox();
            canvas.drawRect(aim.x * s, aim.y * s, (aim.x + aim.width) * s, (aim.y + aim.height) * s, aimPaint);
            canvas.drawText(onFloor ? "Fit the yellow box around the object on the floor, press A"
                            : "Fit the yellow box around the object, " + (int) SET_DISTANCE_CM + " cm away, press A",
                    10 * scaleCanvasDensity, 30 * scaleCanvasDensity, textPaint);
        }
        Rect b = getBox();
        Target t = latest;
        if (b != null) {
            canvas.drawRect(b.x * s, b.y * s, (b.x + b.width) * s, (b.y + b.height) * s, boxPaint);
            canvas.drawText((t.person ? "Person, " : "") + Math.round(t.distanceCm) + " cm", b.x * s, b.y * s - 8 * scaleCanvasDensity, textPaint);
        } else if (t.known && !aimVisible) {
            canvas.drawText("Lost the object - looking for it", 10 * scaleCanvasDensity, 30 * scaleCanvasDensity, textPaint);
        }
    }

    private static Paint outline(int color) {
        Paint paint = new Paint();
        paint.setColor(color);
        paint.setStyle(Paint.Style.STROKE);
        paint.setStrokeWidth(6);
        paint.setAntiAlias(true);
        return paint;
    }

    // ===================== MODEL FILE =====================

    /** The person detector's model, and the pose model next to it (the detector finds it there). */
    private static String unpackPersonModels(Context context) {
        unpackModel(context, PersonDetector.POSE_FILE);
        return unpackModel(context, PersonDetector.MODEL_FILE);
    }

    /** OpenCV can only load a model from a normal file, so the first time, copy it out of the app. */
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

    // ===================== THE PERSON DETECTOR =====================

    /**
     * Finds people in a picture with NanoDet-Plus (a small, fast object detector from the OpenCV model
     * zoo, trained on 80 kinds of thing; only its "person" answers are used). The model file is
     * object_detection_nanodet_2022nov.onnx in TeamCode/src/main/assets.
     *
     * Used by the tracker above to tell when the object it's following is a person, and to measure a
     * person's distance better. Not thread-safe: use one from one thread.
     */
    public static class PersonDetector {

        public static final String MODEL_FILE = "object_detection_nanodet_2022nov.onnx";

        private static final int INPUT = 416;                 // the model looks at a 416 x 416 picture
        private static final int[] STRIDES = {8, 16, 32};
        private static final int CLASSES = 80;
        private static final int PERSON = 0;
        private static final int REG_MAX = 7;                 // each box side is a spread over 8 distance steps
        /** How sure (0..1) it must be that it's a person. Strict enough that a cone or a coat isn't one. */
        public static final double MIN_SCORE = 0.4;
        /**
         * Less sure will do when we already know we're following a person and just need to find them again
         * (side-on, half out of view, far away): it finds them far more often.
         */
        public static final double FOLLOW_SCORE = 0.35;
        private static final double SAME_PERSON = 0.5;        // boxes overlapping this much are one person
        private static final Scalar MEAN = new Scalar(103.53, 116.28, 123.675);
        private static final Scalar STD = new Scalar(57.375, 57.12, 58.395);

        private final Net net;
        private final List<String> outputs;
        private final Net pose;                               // null if its model file isn't there
        private final List<String> poseOutputs;

        /** MediaPipe Pose (OpenCV model zoo), in the same folder as the detector's model. */
        public static final String POSE_FILE = "pose_estimation_mediapipe_2023mar.onnx";

        public PersonDetector(String modelPath) {
            net = Dnn.readNet(modelPath);
            outputs = net.getUnconnectedOutLayersNames();
            java.io.File poseFile = new java.io.File(new java.io.File(modelPath).getParentFile(), POSE_FILE);
            pose = poseFile.exists() ? Dnn.readNet(poseFile.getPath()) : null;
            poseOutputs = pose == null ? null : pose.getUnconnectedOutLayersNames();
        }

        /** The people in a BGR picture (boxes in that picture's pixels), most certain first. */
        public List<Rect> find(Mat bgr) {
            return find(bgr, false, MIN_SCORE);
        }

        /**
         * The people in a picture (boxes in that picture's pixels), at least minScore sure, most certain first.
         * @param rgb true if the picture is RGB or RGBA (as FTC gives them), false if it's BGR
         */
        public List<Rect> find(Mat picture, boolean rgb, double minScore) {
            long start = System.nanoTime();
            List<Rect> people = look(picture, rgb, minScore);
            slowDownLikeTheHub(start); // (in the WallE Simulator only)
            return people;
        }

        /**
         * The people in a picture, as find(), but each checked by the pose model: it must find a body (shoulders,
         * hips, arms, legs...) in the box. The detector alone sometimes takes a plain wall, a coat or a chair for a
         * person; the pose model was trained only on people's bodies, and finds none there.
         */
        public List<Rect> findChecked(Mat picture, boolean rgb, double minScore) {
            List<Rect> people = new ArrayList<>();
            for (Rect p : find(picture, rgb, minScore)) {
                if (looksLikePerson(picture, rgb, p)) {
                    people.add(p);
                }
            }
            return people;
        }

        /** Does the pose model find a person's body in this box? (Yes if it isn't there to ask.) */
        public boolean looksLikePerson(Mat picture, boolean rgb, Rect box) {
            if (pose == null) {
                return true;
            }
            long start = System.nanoTime();
            // (It found enough of a body to measure. Very close, with only their middle in view, a wider square shows
            // the model more of a body's shape: try that too.)
            boolean body = poseDistance(picture, rgb, box, picture.cols(), CHECK, null) > 0
                    || poseDistance(picture, rgb, box, picture.cols(), CHECK_WIDER, null) > 0;
            slowDownLikeTheHub(start);
            return body;
        }

        /**
         * How far a person is (cm), from their pose: MediaPipe Pose finds 33 points on their body (heels, knees, hips,
         * shoulders, head...), both where they are in the picture and where they are in 3D, in metres, as learnt from
         * many people's photos. OpenCV's solvePnP then finds how far away a body like that must be to look like this.
         * Works whatever their pose, and with their feet or head out of the picture. -1 if it isn't sure.
         * @param focal the camera's focal length in this picture's pixels
         */
        public double poseDistanceCm(Mat picture, boolean rgb, Rect box, double focal) {
            return poseReading(picture, rgb, box, focal)[0];
        }

        /**
         * {distance (cm), the row where their feet are (picture pixels)}: as poseDistanceCm, plus the lowest of their
         * heels and toes as the pose model found them (-1 if not in view). Where the feet meet the floor gives their
         * distance too, and more exactly than the bottom of the detector's box.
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

        /** how: MEASURE (the framing the cut-off correction was learnt with), CHECK, or CHECK_WIDER (see looksLikePerson). */
        private double poseDistance(Mat picture, boolean rgb, Rect box, double focal, int how, double[] feetRow) {
            int w = picture.cols();
            int h = picture.rows();
            // A square round them, as MediaPipe expects (bigger when they're cut off: it needs to see a body's shape).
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
                        seen.add(new Point(x, y));
                        if (feetRow != null && j >= FIRST_FOOT_POINT && y < FEET_EDGE * h && box.y + box.height < FEET_EDGE * h) {
                            feetRow[0] = Math.max(feetRow[0], y); // (heels and toes: 29 to 32)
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
                boolean solved = Calib3d.solvePnP(bodyPoints, seenPoints, camera, new MatOfDouble(), turn, at3d, false, Calib3d.SOLVEPNP_SQPNP);
                if (solved) { // (refined with OpenCV's Levenberg-Marquardt: a little more accurate on WallE's recordings)
                    Calib3d.solvePnPRefineLM(bodyPoints, seenPoints, camera, new MatOfDouble(), turn, at3d);
                }
                // How far their hips are: ahead and to the side (the camera looks level, so height doesn't count).
                // Cut off by the picture, it reads a little near: CUT_OFF_POSE_READS, learnt from recordings.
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
        private static final int FIRST_FOOT_POINT = 29;
        /** Their heels and toes, and the detector's box, must end above this fraction of the picture's height to count. */
        private static final double FEET_EDGE = 0.985;
        /**
         * When a person is cut off by the picture, the pose distance reads this many times as far as with all of them
         * in view (it reads near). Learnt from 351 pictures of a realistic person in the WallE Simulator, facing it.
         */
        private static final double CUT_OFF_POSE_READS = 0.949;

        /** The WallE Simulator runs on a laptop, many times faster than the Control Hub: this makes a look as slow. */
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
            // Shrink to fit a 416 x 416 square, keeping its shape, with black bars to fill.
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
                // The model wants RGB. Shrink first: less to convert.
                Imgproc.resize(picture, square, new Size(newWidth, newHeight), 0, 0, Imgproc.INTER_AREA);
                if (!rgb) {
                    Imgproc.cvtColor(square, rgbPicture, Imgproc.COLOR_BGR2RGB);
                } else if (square.channels() == 4) {
                    Imgproc.cvtColor(square, rgbPicture, Imgproc.COLOR_RGBA2RGB);
                } else {
                    square.copyTo(rgbPicture);
                }
                Core.copyMakeBorder(rgbPicture, square, top, INPUT - newHeight - top, left, INPUT - newWidth - left,
                        Core.BORDER_CONSTANT, new Scalar(0, 0, 0));
                square.convertTo(square, CvType.CV_32FC3);
                Core.subtract(square, MEAN, square);
                Core.divide(square, STD, square);
                blob = Dnn.blobFromImage(square);
                net.setInput(blob);
                net.forward(results, outputs);
                return people(results, top, left, (double) picture.cols() / newWidth, (double) picture.rows() / newHeight,
                        picture.cols(), picture.rows(), minScore);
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

        /** Turns the model's answers into person boxes, keeping only the best of overlapping ones. */
        private static List<Rect> people(List<Mat> results, int top, int left, double scaleX, double scaleY, int width, int height,
                                         double minScore) {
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
                }
            }
            return kept;
        }

        /** One side's predicted distance from the cell's centre: the average of its 8 steps (softmax). */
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

        /** How much two boxes overlap: shared area / combined area (0..1). */
        /**
         * What a person's clothes look like: colour histograms (hue, saturation and brightness: Swain and Ballard's
         * colour indexing, 1991) of the middle of their top half and of their bottom half. Telling them from someone
         * else, and finding them again, by comparing these (sameClothes). Null if the box is too small.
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
                int middle = box.y + box.height / 2 - y0; // (top half: shirt; bottom half: trousers)
                middle = Math.max(1, Math.min(hsv.rows() - 1, middle));
                Mat[] halves = {hsv.rowRange(0, middle), hsv.rowRange(middle, hsv.rows())};
                for (int h = 0; h < 2; h++) {
                    Mat hist = new Mat();
                    Imgproc.calcHist(java.util.Collections.singletonList(halves[h]), new MatOfInt(0, 1, 2), new Mat(), hist, new MatOfInt(8, 4, 4),
                            new MatOfFloat(0, 180, 0, 256, 0, 256));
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

        private static final int CLOTHES_BINS = 8 * 4 * 4;

        /** How alike two people's clothes are: 1 the same colours, 0 nothing alike (Bhattacharyya coefficient). */
        public static double sameClothes(float[] a, float[] b) {
            if (a == null || b == null) {
                return -1;
            }
            double[] half = new double[2];
            for (int k = 0; k < a.length; k++) {
                half[k / CLOTHES_BINS] += Math.sqrt(a[k] * b[k]);
            }
            return Math.min(half[0], half[1]); // (both halves must match: the same shirt but other trousers isn't them)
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
