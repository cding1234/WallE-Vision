import nu.pattern.OpenCV;
import org.firstinspires.ftc.teamcode.PersonTracker;
import org.opencv.core.*; import org.opencv.imgcodecs.Imgcodecs; import org.opencv.imgproc.Imgproc;
import java.nio.file.*; import java.util.*;
/** The person tracker on a recording: choose the person (yellow box on them, A), then how well they're kept. */
public class PersonEval {
    static final double ROUGH = Double.parseDouble(System.getProperty("rough", "0"));
    // -Dwide=120: as a 120-degree camera would see it (the footage was filmed at 70 degrees): shrunk by
    // tan(35)/tan(60) in the middle of the picture, with plain background colour around it (what's out there wasn't filmed).
    // -Dfisheye=true: and with a fisheye lens's bending (equidistant), as many ultrawide webcams have.
    static final double WIDE = Double.parseDouble(System.getProperty("wide", "0"));
    static final boolean FISHEYE = Boolean.getBoolean("fisheye");
    static final double SHRINK = WIDE > 0 ? Math.tan(Math.toRadians(35)) / Math.tan(Math.toRadians(WIDE / 2)) : 1;
    static Mat fishX, fishY;
    /** Where a point of the filmed picture ends up in the wide one. */
    static double[] toWide(double x, double y) {
        double u = 320 + (x - 320) * SHRINK, v = 240 + (y - 240) * SHRINK;
        if (FISHEYE) { // rectilinear radius r = f tan(t)  ->  fisheye radius f' t
            double fr = 320 / Math.tan(Math.toRadians(WIDE / 2)), ff = 320 / Math.toRadians(WIDE / 2);
            double dx = u - 320, dy = v - 240, r = Math.hypot(dx, dy);
            if (r > 0) { double k = ff * Math.atan(r / fr) / r; u = 320 + dx * k; v = 240 + dy * k; }
        }
        return new double[] {u, v};
    }
    static Mat widen(Mat src) {
        Mat canvas = new Mat(480, 640, src.type(), Core.mean(src)); // (plain: what's out there wasn't filmed)
        Mat small = new Mat(); Imgproc.resize(src, small, new Size(Math.round(640 * SHRINK), Math.round(480 * SHRINK)), 0, 0, Imgproc.INTER_AREA);
        int x0 = (640 - small.cols()) / 2, y0 = (480 - small.rows()) / 2;
        small.copyTo(canvas.submat(new org.opencv.core.Rect(x0, y0, small.cols(), small.rows())));
        if (!FISHEYE) return canvas;
        if (fishX == null) { // for each pixel of the fisheye picture, where it comes from in the rectilinear one
            fishX = new Mat(480, 640, CvType.CV_32F); fishY = new Mat(480, 640, CvType.CV_32F);
            double fr = 320 / Math.tan(Math.toRadians(WIDE / 2)), ff = 320 / Math.toRadians(WIDE / 2);
            for (int v = 0; v < 480; v++) for (int u = 0; u < 640; u++) {
                double dx = u - 320, dy = v - 240, r = Math.hypot(dx, dy), k = r == 0 ? 1 : fr * Math.tan(Math.min(1.5, r / ff)) / r;
                fishX.put(v, u, 320 + dx * k); fishY.put(v, u, 240 + dy * k);
            }
        }
        Mat out = new Mat(); Imgproc.remap(canvas, out, fishX, fishY, Imgproc.INTER_LINEAR, Core.BORDER_REPLICATE, new Scalar(0));
        return out;
    }
    static final Random rnd = new Random(3);
    /** As a real webcam in a real room might see it: brighter or darker, more or less contrast, a colour cast, noise. */
    static Mat rough(Mat in, Random r) {
        Mat out = new Mat(); double gain = 1 + ROUGH * (r.nextDouble() * 0.8 - 0.45);
        in.convertTo(out, CvType.CV_32FC3);
        Core.multiply(out, new Scalar(gain * (1 + ROUGH * (r.nextDouble() - 0.5) * 0.3), gain, gain * (1 + ROUGH * (r.nextDouble() - 0.5) * 0.3)), out);
        Core.add(out, new Scalar(ROUGH * (r.nextDouble() - 0.5) * 40, ROUGH * (r.nextDouble() - 0.5) * 40, ROUGH * (r.nextDouble() - 0.5) * 40), out);
        Mat noise = new Mat(out.size(), out.type()); Core.randn(noise, 0, 10 * ROUGH); Core.add(out, noise, out);
        out.convertTo(out, CvType.CV_8UC3); in.release(); return out;
    }

    public static void main(String[] a) throws Exception {
        OpenCV.loadLocally();
        Path set = Path.of(a[0]);
        List<String[]> rows = new ArrayList<>();
        for (String l : Files.readAllLines(set.resolve("labels.csv"))) rows.add(l.split(","));
        rows.sort(Comparator.comparingInt(r -> Integer.parseInt(r[0])));
        Map<String, int[]> whoGot = new TreeMap<>();
        String mem = System.getProperty("mem"); PersonTracker t = mem == null ? new PersonTracker(a[1]) : new PersonTracker(a[1], mem);
        java.util.Map<String, Integer> labelsSeen = new java.util.TreeMap<>(); String firstWho = null;
        t.init(640, 480, null);
        int from = Integer.getInteger("start", 0), skip = Integer.getInteger("skip", 1);
        long pace = Long.getLong("pace", 33);
        String[] bs = System.getProperty("bounds", "0").split(",");
        int parts = bs.length; int[] bounds = new int[parts + 1]; for (int q = 0; q < parts; q++) bounds[q] = Integer.parseInt(bs[q]); bounds[parts] = 99999;
        double[] err = new double[parts]; int[] n = new int[parts];
        int visible = 0, kept = 0, wrong = 0, losses = 0, chosenAt = -1; boolean had = true;
        double jitter = 0, lastEst = -1, lastReal = -1; int jitterN = 0; // (how much the reading moves while they stand still)
        StringBuilder timeline = new StringBuilder();
        // -Dhide=from-to,from-to: paint over the person we follow in those pictures, so WallE loses them (with anyone else
        // still in view). Counts pictures it was locked on to someone else meanwhile, and how soon it found them again.
        List<int[]> hides = new ArrayList<>();
        for (String h : System.getProperty("hide", "").split(",")) if (h.contains("-")) hides.add(new int[] {Integer.parseInt(h.split("-")[0]), Integer.parseInt(h.split("-")[1])});
        int hiddenPics = 0, onSomeoneElse = 0, refoundTotal = 0, refound = 0, neverFound = 0; int afterHide = -1; boolean lostDuring = false, wasRelocked = false; int relocks = 0;
        StringBuilder hideLog = new StringBuilder();
        for (int i = from; i < rows.size(); i++) {
            if ((i - from) % skip != 0) continue;
            long t0 = System.currentTimeMillis();
            Mat bgr = Imgcodecs.imread(set.resolve(String.format("%05d.jpg", Integer.parseInt(rows.get(i)[0]))).toString());
            if (ROUGH > 0) bgr = rough(bgr, rnd);
            String[] tb = rows.get(i)[3].split(" ");
            double bx = Double.parseDouble(tb[0]), by = Double.parseDouble(tb[1]), bw = Double.parseDouble(tb[2]), bh = Double.parseDouble(tb[3]);
            if (WIDE > 0) { // (as a wider camera would see it: everything smaller, the footage in the middle; see widen())
                bgr = widen(bgr);
                double[] w0 = toWide(bx, by), w1 = toWide(bx + bw, by + bh);
                bx = w0[0]; by = w0[1]; bw = w1[0] - w0[0]; bh = w1[1] - w0[1];
            }
            boolean hideNow = false;
            for (int[] h : hides) hideNow |= i >= h[0] && i <= h[1];
            if (hideNow) { // (a grey patch a little bigger than them: nothing for the detector to find)
                org.opencv.core.Rect r = new org.opencv.core.Rect((int) (bx - 0.15 * bw), (int) (by - 0.05 * bh), (int) (1.3 * bw), (int) (1.1 * bh));
                int x0 = Math.max(0, r.x), y0 = Math.max(0, r.y), x1 = Math.min(640, r.x + r.width), y1 = Math.min(480, r.y + r.height);
                if (x1 > x0 && y1 > y0) Imgproc.rectangle(bgr, new org.opencv.core.Point(x0, y0), new org.opencv.core.Point(x1, y1), Core.mean(bgr), -1);
            }
            if (System.getProperty("save") != null && i % 150 == 0) Imgcodecs.imwrite(System.getProperty("save") + String.format("/%05d.jpg", i), bgr);
            Mat rgb = new Mat(); Imgproc.cvtColor(bgr, rgb, Imgproc.COLOR_BGR2RGB);
            if (chosenAt >= 0 && !t.getTarget().known && i <= chosenAt + 3) {
                if (Boolean.getBoolean("trace")) System.out.println("  couldn't choose them at pic " + chosenAt + ": " + t.getMessage());
                chosenAt = -1; // (didn't work: as a driver would, try again)
            }
            if (chosenAt < 0 && t.peopleInView() > 0) { // move the yellow box onto them with RB, then press A
                Rect lit = t.getHighlighted();
                boolean onThem = lit != null && Math.abs(lit.x + lit.width / 2.0 - (bx + bw / 2)) < Math.max(40, lit.width / 2.0);
                if (onThem) { t.choosePerson(); chosenAt = i; } else t.highlightNext(1);
            }
            t.processFrame(rgb, System.nanoTime()); bgr.release(); rgb.release();
            long spent = System.currentTimeMillis() - t0; if (spent < pace * skip) Thread.sleep(pace * skip - spent);
            if (chosenAt < 0 || i <= chosenAt + 1) continue;
            double vx = Math.max(0, Math.min(640, bx + bw) - Math.max(0, bx)), vy = Math.max(0, Math.min(480, by + bh) - Math.max(0, by));
            double inView = vx * vy / Math.max(1, bw * bh);
            PersonTracker.Target g = t.getTarget();
            for (String lb : t.getPeopleLabels()) labelsSeen.merge(lb.isEmpty() ? "(none yet)" : lb, 1, Integer::sum);
            if (firstWho == null && !t.followedLabel().isEmpty()) firstWho = t.followedLabel() + " at pic " + i;
            boolean has = g.seen; char c;
            if (!hides.isEmpty()) {
                if (hideNow) {
                    hiddenPics++;
                    // (Once it's lost them, anything it locks on to while they're still hidden is someone else.)
                    if (has && lostDuring) { onSomeoneElse++; if (!wasRelocked) relocks++; }
                    wasRelocked = has && lostDuring;
                    if (!has) lostDuring = true;
                    afterHide = -2;
                } else if (afterHide == -2) {
                    afterHide = 0; // (they're back in view)
                }
                if (afterHide >= 0) {
                    boolean on = has && Math.abs(g.centerX - (bx + bw / 2)) < Math.max(40, 0.5 * bw);
                    if (on) { refound++; refoundTotal += afterHide; hideLog.append(" found again after ").append(afterHide).append(" pics |"); afterHide = -1; }
                    else if (++afterHide > 150) { neverFound++; hideLog.append(" not found again in 150 pics |"); afterHide = -1; }
                }
            }
            // Which label each person got: the one we follow (their real box) or someone else.
            { List<org.opencv.core.Rect> ps = t.getPeople(); List<String> ls = t.getPeopleLabels();
              for (int q = 0; q < Math.min(ps.size(), ls.size()); q++) { if (ls.get(q).isEmpty()) continue;
                org.opencv.core.Rect pr = ps.get(q); boolean isThem = inView >= 0.4 && Math.abs(pr.x + pr.width / 2.0 - (bx + bw / 2)) < Math.max(40, 0.5 * bw);
                whoGot.computeIfAbsent(ls.get(q), k -> new int[2])[isThem ? 0 : 1]++; } }
            if (inView >= 0.4) {
                visible++;
                if (has) {
                    boolean on = Math.abs(g.centerX - (bx + bw / 2)) < Math.max(40, 0.5 * bw);
                    if (on) {
                        kept++; c = '#';
                        double real = Double.parseDouble(rows.get(i)[1]);
                        int p = 0; while (p + 1 < parts && i >= bounds[p + 1]) p++;
                        err[p] += Math.abs(g.distanceCm - real) / real * 100; n[p]++;
                        if (lastEst > 0 && Math.abs(real - lastReal) < 0.3) { jitter += Math.abs(g.distanceCm - lastEst); jitterN++; }
                        lastEst = g.distanceCm; lastReal = real;
                    } else { wrong++; c = 'X'; }
                } else c = '-';
            } else c = has ? 'o' : ' ';
            if (had && !has && inView >= 0.4) losses++;
            had = has || inView < 0.4;
            timeline.append(c);
            if (Boolean.getBoolean("trace") && i % 10 == 0) System.out.printf(Locale.US, "  pic %d real %s thinks %.0f seen %b people %d%n", i, rows.get(i)[1], g.distanceCm, g.seen, t.peopleInView());
        }
        StringBuilder d = new StringBuilder();
        for (int p = 0; p < parts; p++) d.append(String.format(Locale.US, " %.1f%%", err[p] / Math.max(1, n[p])));
        System.out.printf(Locale.US, "chosen at pic %d | kept %.1f%% of %d visible | wrong %d | lost %d times | distance off%s | standing still, moves %.2f cm a picture%n", chosenAt, 100.0 * kept / Math.max(1, visible), visible, wrong, losses, d, jitter / Math.max(1, jitterN));
        if (Boolean.getBoolean("timeline")) for (int k = 0; k < timeline.length(); k += 100) System.out.println(String.format("%4d ", k) + timeline.substring(k, Math.min(timeline.length(), k + 100)));
        if (!hides.isEmpty()) System.out.printf(Locale.US, "hidden %d pics: lost them %b, then locked on to someone else %d times, for %d pics |%s%n", hiddenPics, lostDuring, relocks, onSomeoneElse, hideLog);
        if (mem != null) { StringBuilder w = new StringBuilder(); whoGot.forEach((k, v) -> w.append(String.format(" %s: on the person we follow %d, on someone else %d |", k, v[0], v[1]))); System.out.println("labels:" + w); }
        if (mem != null) System.out.println("labels seen (frames): " + labelsSeen + " | followed: " + firstWho + " | remembered " + t.peopleRemembered());
        t.close();
    }
}
