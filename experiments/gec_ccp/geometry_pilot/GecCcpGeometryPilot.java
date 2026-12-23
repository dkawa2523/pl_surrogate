import com.comsol.model.Model;
import com.comsol.model.util.ModelUtil;
import java.nio.file.Path;

/** Direct COMSOL pilot for GEC-CCP geometry controllability. */
public class GecCcpGeometryPilot {
  private static final String MODEL =
      "C:/Users/user/Desktop/COMSOL/python_code/argon_gec_ccp_base4.mph";
  // Relative paths are resolved under comsolbatch -outputdir.
  private static final String OUT = "gec_geometry_pilot_v1";

  private static final String[][] CASES = {
    {"gap_low", "22.86[mm]", "53.8[mm]", "3.0[mm]"},
    {"gap_high", "27.94[mm]", "53.8[mm]", "3.0[mm]"},
    {"r1_low", "25.4[mm]", "53.0[mm]", "3.0[mm]"},
    {"r1_high", "25.4[mm]", "56.8[mm]", "3.0[mm]"},
    {"dielectric_low", "25.4[mm]", "53.8[mm]", "1.5[mm]"},
    {"dielectric_high", "25.4[mm]", "53.8[mm]", "3.8[mm]"}
  };

  private static void export(Model model, String tag, Path path) {
    model.result().export(tag).set("filename", path.toString().replace('\\', '/'));
    model.result().export(tag).run();
  }

  public static void main(String[] args) throws Exception {
    for (String[] row : CASES) {
      String id = row[0];
      Path caseDir = Path.of(OUT, id);
      System.out.println("CASE_START " + id);
      long started = System.nanoTime();
      String modelTag = "GecCcp_" + id;
      try {
        Model model = ModelUtil.load(modelTag, MODEL);
        model.param("par2").set("PP0", "3");
        model.param("par2").set("PA", "0.1");
        model.param("par2").set("gamma", "0.04");
        model.param().set("P0", "PP0[W]");
        model.param().set("L", row[1]);
        model.param().set("R1", row[2]);
        model.param().set("dThick", row[3]);
        model.component("comp1").geom("geom1").run();
        model.component("comp1").mesh("mesh1").run();
        model.study("std1").run();
        model.study("std3").run();
        export(model, "data1", caseDir.resolve("ne.csv"));
        export(model, "data2", caseDir.resolve("te.csv"));
        export(model, "data4", caseDir.resolve("ni.csv"));
        double elapsed = (System.nanoTime() - started) / 1.0e9;
        System.out.println("CASE_DONE " + id + " elapsed_s=" + elapsed);
      } catch (Exception exception) {
        System.out.println("CASE_FAILED " + id + " " + exception);
      } finally {
        ModelUtil.remove(modelTag);
      }
    }
  }
}
