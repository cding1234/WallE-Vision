import org.firstinspires.ftc.teamcode.PersonTracker.PersonDetector;
import org.opencv.core.*; import org.opencv.imgcodecs.Imgcodecs; import org.opencv.imgproc.Imgproc;
import java.io.File; import java.util.*;
/**
 * Faces, tested on LFW (Labelled Faces in the Wild: real photos of people, several each). Each photo is shrunk so the
 * eyes are as far apart as WallE's camera would see them (-Deyes=, pixels), then labelled as WallE does: how often
 * we get a face at all, how alike the same person / different people are, and mix-ups when people come and go.
 */
public class FaceEval {
    public static void main(String[] a) throws Exception {
        nu.pattern.OpenCV.loadLocally();
        PersonDetector d = new PersonDetector(a[0]);
        double eyes = Double.parseDouble(System.getProperty("eyes", "14"));
        Map<Integer, List<float[]>> faces = new TreeMap<>();
        int tried = 0, got = 0;
        for (File f : Objects.requireNonNull(new File(a[1]).listFiles((x, n) -> n.endsWith(".jpg")))) {
            int id = Integer.parseInt(f.getName().split("_")[0]);
            Mat m = Imgcodecs.imread(f.getPath());
            Mat small = new Mat(); double k = eyes / 42.0; // (LFW's eyes are about 42 pixels apart)
            Imgproc.resize(m, small, new Size(), k, k, Imgproc.INTER_AREA);
            tried++;
            float[] v = d.faceIn(small, false, new Rect(0, 0, small.cols(), small.rows()));
            if (v != null) { got++; faces.computeIfAbsent(id, x -> new ArrayList<>()).add(v); }
            m.release(); small.release();
        }
        List<Double> same = new ArrayList<>(), other = new ArrayList<>();
        List<Integer> ids = new ArrayList<>(); for (var e : faces.entrySet()) if (e.getValue().size() >= 4) ids.add(e.getKey());
        Random r = new Random(1);
        for (int id : ids) { List<float[]> v = faces.get(id);
            for (int i = 1; i < v.size(); i++) same.add(PersonDetector.sameFace(v.get(0), v.get(i)));
            for (int i = 0; i < 6; i++) { int o = ids.get(r.nextInt(ids.size())); if (o != id) other.add(PersonDetector.sameFace(v.get(0), faces.get(o).get(0))); } }
        System.out.printf(Locale.US, "eyes %.0f px: a face in %d of %d photos (%.0f%%) | same person %s | different people %s%n", eyes, got, tried, 100.0 * got / tried, pct(same), pct(other));
        double rec = Double.parseDouble(System.getProperty("recognise", "0.40")), newer = Double.parseDouble(System.getProperty("newFace", "0.30"));
        int lab = 0, mix = 0, split = 0, unl = 0;
        for (int g = 0; g < 20; g++) { // 20 groups of 6 people, each comes twice, in random order
            Collections.shuffle(ids, new Random(g)); List<Integer> grp = ids.subList(0, Math.min(6, ids.size()));
            List<Integer> who = new ArrayList<>(); List<List<float[]>> mem = new ArrayList<>(); Map<Integer, Set<Integer>> labels = new HashMap<>();
            List<int[]> order = new ArrayList<>(); for (int id : grp) { order.add(new int[] {id, 0}); order.add(new int[] {id, 1}); }
            Collections.shuffle(order, new Random(100 + g));
            for (int[] o : order) {
                List<float[]> v = faces.get(o[0]); int half = v.size() / 2;
                List<float[]> visit = o[1] == 0 ? v.subList(0, half) : v.subList(half, v.size());
                int label = -1;
                for (float[] f : visit) {
                    int best = -1; double bs = -1, second = -1;
                    for (int m = 0; m < mem.size(); m++) { double s = -1; for (float[] x : mem.get(m)) s = Math.max(s, PersonDetector.sameFace(x, f));
                        if (s > bs) { second = bs; bs = s; best = m; } else if (s > second) second = s; }
                    if (best >= 0 && bs >= rec && bs - second >= 0.05) { label = best; mem.get(best).add(f); break; }
                    if (bs < newer) { mem.add(new ArrayList<>(List.of(f))); who.add(o[0]); label = mem.size() - 1; break; }
                }
                if (label < 0) { unl++; continue; }
                lab++; if (who.get(label) != o[0]) mix++;
                labels.computeIfAbsent(o[0], x -> new HashSet<>()).add(label);
            }
            for (Set<Integer> l : labels.values()) if (l.size() > 1) split++;
        }
        System.out.printf("  labelling (recognise %.2f, new under %.2f): %d visits labelled, %d mixed up, %d people split, %d unlabelled (of 240)%n", rec, newer, lab, mix, split, unl);
    }
    static String pct(List<Double> v) { if (v.isEmpty()) return "-"; Collections.sort(v); return String.format(Locale.US, "5%% %.2f median %.2f 95%% %.2f", v.get(v.size() / 20), v.get(v.size() / 2), v.get(v.size() * 19 / 20)); }
}
