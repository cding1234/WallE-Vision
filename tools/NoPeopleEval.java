import nu.pattern.OpenCV;
import org.firstinspires.ftc.teamcode.PersonTracker;
import org.opencv.core.*; import org.opencv.imgcodecs.Imgcodecs; import org.opencv.imgproc.Imgproc;
import java.io.File; import java.util.*;
/** Footage with nobody in it (walls, furniture): how often the tracker shows someone anyway (a false person). */
public class NoPeopleEval {
    public static void main(String[] a) throws Exception {
        OpenCV.loadLocally();
        int frames = 0, withSomeone = 0;
        StringBuilder each = new StringBuilder();
        for (File set : Objects.requireNonNull(new File(a[0]).listFiles(File::isDirectory))) {
            PersonTracker t = new PersonTracker(a[1]);
            t.init(640, 480, null);
            File[] pics = set.listFiles((d, n) -> n.endsWith(".jpg"));
            Arrays.sort(pics);
            int here = 0;
            for (File f : pics) {
                long t0 = System.currentTimeMillis();
                Mat bgr = Imgcodecs.imread(f.getPath()); Mat rgb = new Mat(); Imgproc.cvtColor(bgr, rgb, Imgproc.COLOR_BGR2RGB);
                t.processFrame(rgb, System.nanoTime()); bgr.release(); rgb.release();
                long spent = System.currentTimeMillis() - t0; if (spent < 33) Thread.sleep(33 - spent);
                frames++;
                if (t.peopleInView() > 0) { withSomeone++; here++; }
            }
            each.append(String.format(" %s %d/%d", set.getName(), here, pics.length));
            t.close();
        }
        System.out.printf(Locale.US, "no one there, but a person shown in %d of %d pictures (%.1f%%) |%s%n", withSomeone, frames, 100.0 * withSomeone / frames, each);
    }
}
