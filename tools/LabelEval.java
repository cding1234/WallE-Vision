import org.firstinspires.ftc.teamcode.PersonTracker.PersonDetector;
import org.opencv.core.*; import org.opencv.imgcodecs.Imgcodecs;
import java.io.File; import java.util.*;
/**
 * Labelling people, tested on Market-1501 (real photos of 750 people, each seen by several cameras). People walk up one at
 * a time, in random order, each seen in a few looks; we label them as WallE does and count mix-ups (someone given another
 * person's label) and splits (one person given two labels).
 */
public class LabelEval {
    record Shot(int id, float[] look, float[] colours) {}
    public static void main(String[] a) throws Exception {
        nu.pattern.OpenCV.loadLocally();
        PersonDetector d = new PersonDetector(a[0]);
        File dir = new File(a[1]);
        int people = Integer.getInteger("people", 200);
        Map<Integer, List<File>> byId = new TreeMap<>();
        for (File f : Objects.requireNonNull(dir.listFiles((x, n) -> n.endsWith(".jpg")))) {
            int id = Integer.parseInt(f.getName().split("_")[0]); // (-1 and 0000: junk and distractor pictures)
            if (id <= 0) continue;
            byId.computeIfAbsent(id, k -> new ArrayList<>()).add(f);
        }
        List<Integer> ids = new ArrayList<>(byId.keySet()); Collections.shuffle(ids, new Random(Long.getLong("seed", 1)));
        ids = ids.subList(0, Math.min(people, ids.size()));
        // Each person: a few sightings (from different cameras where possible).
        List<List<Shot>> sightings = new ArrayList<>();
        List<Double> sameLook = new ArrayList<>(), otherLook = new ArrayList<>(), sameCol = new ArrayList<>(), otherCol = new ArrayList<>();
        for (int id : ids) {
            List<File> fs = byId.get(id); Collections.shuffle(fs, new Random(id));
            List<Shot> shots = new ArrayList<>();
            for (File f : fs.subList(0, Math.min(6, fs.size()))) {
                Mat m = Imgcodecs.imread(f.getPath()); Rect all = new Rect(0, 0, m.cols(), m.rows());
                shots.add(new Shot(id, d.describe(m, false, all), PersonDetector.clothes(m, false, all))); m.release();
            }
            sightings.add(shots);
        }
        // How alike: the same person (different photos) vs different people.
        Random r = new Random(2);
        for (int i = 0; i < sightings.size(); i++) {
            List<Shot> s = sightings.get(i);
            for (int k = 1; k < s.size(); k++) { sameLook.add(PersonDetector.samePerson(s.get(0).look(), s.get(k).look())); sameCol.add(PersonDetector.sameClothes(s.get(0).colours(), s.get(k).colours())); }
            for (int k = 0; k < 5; k++) { List<Shot> o = sightings.get(r.nextInt(sightings.size())); if (o == s) continue;
                otherLook.add(PersonDetector.samePerson(s.get(0).look(), o.get(0).look())); otherCol.add(PersonDetector.sameClothes(s.get(0).colours(), o.get(0).colours())); }
        }
        System.out.println("OSNet   same person " + pct(sameLook) + " | different people " + pct(otherLook));
        System.out.println("colours same person " + pct(sameCol) + " | different people " + pct(otherCol));
        String rule = System.getProperty("rule", "current");
        System.out.println("rule " + rule + ": " + simulate(sightings, rule));
    }

    static String pct(List<Double> v) { Collections.sort(v); return String.format(Locale.US, "5%% %.2f  median %.2f  95%% %.2f", v.get(v.size() / 20), v.get(v.size() / 2), v.get(v.size() * 19 / 20)); }

    /** People walk up in turn (each sighting is a look); label them with a rule; count mix-ups and splits. */
    static String simulate(List<List<Shot>> sightings, String rule) {
        double recognise = Double.parseDouble(System.getProperty("recognise", "0.7")), newPerson = Double.parseDouble(System.getProperty("newPerson", "0.5"));
        double margin = Double.parseDouble(System.getProperty("margin", "0"));
        boolean both = rule.contains("both"), learn = !rule.contains("nolearn");
        List<List<float[]>> memLook = new ArrayList<>(); List<List<float[]>> memCol = new ArrayList<>(); List<Integer> memWho = new ArrayList<>();
        int mixups = 0, labelled = 0, looks = 0, unlabelled = 0; Map<Integer, Set<Integer>> labelsOf = new HashMap<>();
        Random r = new Random(3);
        List<int[]> order = new ArrayList<>(); // (person, visit): each person visits twice, at different times
        for (int i = 0; i < sightings.size(); i++) { order.add(new int[] {i, 0}); order.add(new int[] {i, 1}); }
        Collections.shuffle(order, r);
        for (int[] o : order) {
            List<Shot> s = sightings.get(o[0]); int half = s.size() / 2; if (half == 0) continue;
            List<Shot> visit = o[1] == 0 ? s.subList(0, half) : s.subList(half, s.size());
            int label = -1; int votes = 0, needVotes = Integer.getInteger("votes", 1); int candidate = -1;
            for (Shot shot : visit) {
                looks++;
                int best = -1; double bestS = -1, second = -1;
                for (int m = 0; m < memLook.size(); m++) {
                    double sl = -1;
                    for (float[] x : memLook.get(m)) sl = Math.max(sl, PersonDetector.samePerson(x, shot.look()));
                    if (both) { double sc = -1; for (float[] x : memCol.get(m)) sc = Math.max(sc, PersonDetector.sameClothes(x, shot.colours())); sl = (sl + sc) / 2; }
                    if (sl > bestS) { second = bestS; bestS = sl; best = m; } else if (sl > second) second = sl;
                }
                if (label < 0) {
                    if (best >= 0 && bestS >= recognise && bestS - second >= margin) {
                        if (candidate == best) votes++; else { candidate = best; votes = 1; }
                        if (votes >= needVotes) label = best;
                    } else if (bestS < newPerson) {
                        if (candidate == -2) votes++; else { candidate = -2; votes = 1; }
                        if (votes >= needVotes) {
                            memLook.add(new ArrayList<>(List.of(shot.look()))); memCol.add(new ArrayList<>(List.of(shot.colours()))); memWho.add(s.get(0).id());
                            label = memLook.size() - 1;
                        }
                    }
                } else if (learn && memLook.get(label).size() < 8) { memLook.get(label).add(shot.look()); memCol.get(label).add(shot.colours()); }
            }
            if (label < 0) { unlabelled++; continue; }
            labelled++;
            if (memWho.get(label) != s.get(0).id()) mixups++;
            labelsOf.computeIfAbsent(s.get(0).id(), k -> new HashSet<>()).add(label);
        }
        int split = 0; for (Set<Integer> l : labelsOf.values()) if (l.size() > 1) split++;
        System.out.printf("NUMBERS %d %d %d %d%n", labelled, mixups, split, unlabelled);
        return String.format(Locale.US, "%d visits labelled, %d mixed up with someone else (%.1f%%), %d people split into two labels, %d visits left unlabelled",
                labelled, mixups, 100.0 * mixups / Math.max(1, labelled), split, unlabelled);
    }
}
