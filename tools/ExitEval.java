import nu.pattern.OpenCV;
import org.firstinspires.ftc.teamcode.PersonTracker;
import org.opencv.core.*; import org.opencv.imgcodecs.Imgcodecs; import org.opencv.imgproc.Imgproc;
import java.nio.file.*; import java.util.*;
/** The person walks out of the picture to the left or right: does the tracker say which side they went (exitSide)? */
public class ExitEval {
    public static void main(String[] a) throws Exception {
        OpenCV.loadLocally();
        Path set = Path.of(a[0]);
        List<String[]> rows = new ArrayList<>();
        for (String l : Files.readAllLines(set.resolve("labels.csv"))) rows.add(l.split(","));
        rows.sort(Comparator.comparingInt(r -> Integer.parseInt(r[0])));
        PersonTracker t = new PersonTracker(a[1]);
        t.init(640, 480, null);
        boolean chosen = false, out = false; int side = 0, outFor = 0, exits = 0, right = 0, middle = 0, wrong = 0, stillSees = 0;
        StringBuilder log = new StringBuilder();
        for (String[] r : rows) {
            long t0 = System.currentTimeMillis();
            Mat bgr = Imgcodecs.imread(set.resolve(String.format("%05d.jpg", Integer.parseInt(r[0]))).toString());
            Mat rgb = new Mat(); Imgproc.cvtColor(bgr, rgb, Imgproc.COLOR_BGR2RGB);
            if (!chosen && t.peopleInView() > 0) { t.choosePerson(); chosen = true; }
            t.processFrame(rgb, System.nanoTime()); bgr.release(); rgb.release();
            long spent = System.currentTimeMillis() - t0; if (spent < 33) Thread.sleep(33 - spent);
            String[] b = r[3].split(" ");
            double bx = Double.parseDouble(b[0]), bw = Double.parseDouble(b[2]);
            double sidewaysM = Double.parseDouble(r[2]);
            // (Fully out of the picture: at 2.2 m the webcam sees about 1.6 m to each side, and they're about 0.25 m wide.)
            boolean gone = Math.abs(sidewaysM) > 1.9;
            PersonTracker.Target g = t.getTarget();
            if (gone && !out) { out = true; outFor = 0; side = sidewaysM > 0 ? 1 : -1; }
            if (!gone) out = false;
            if (out && ++outFor == 45) { // a second and a half after they went: what does it say?
                exits++;
                String says = g.seen ? "still sees them" : g.exitSide < 0 ? "left" : g.exitSide > 0 ? "right" : "middle";
                if (g.seen) stillSees++; else if (g.exitSide == side) right++; else if (g.exitSide == 0) middle++; else wrong++;
                log.append(String.format(" pic %s went %s, says %s |", r[0], side < 0 ? "left" : "right", says));
            }
        }
        System.out.printf(Locale.US, "left the picture %d times: said the right side %d, the middle %d, the wrong side %d, still thought it saw them %d |%s%n", exits, right, middle, wrong, stillSees, log);
        t.close();
    }
}
