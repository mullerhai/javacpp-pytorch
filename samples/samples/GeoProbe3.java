import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.geometric.data.NodeStorage;
import org.bytedeco.pytorch.geometric.metrics.*;
import org.bytedeco.pytorch.global.torch;

public class GeoProbe3 {
    static float[] f(Tensor t) {
        t = t.contiguous();
        org.bytedeco.javacpp.FloatPointer p = t.data_ptr_float();
        float[] out = new float[(int) t.numel()];
        p.get(out);
        return out;
    }

    public static void main(String[] args) {
        System.out.println("=== Storage.to dtype ===");
        NodeStorage st = new NodeStorage();
        Tensor ei = torch.tensor(new long[]{0, 1, 1, 2}).reshape(new long[]{2, 2}).to(torch.kLong());
        st.put("edge_index", ei);
        System.out.println("scalar_type before = " + ((Tensor) st.get("edge_index")).scalar_type());
        st.to("cpu");
        Tensor after = (Tensor) st.get("edge_index");
        System.out.println("scalar_type after  = " + after.scalar_type());
        System.out.println("after values = " + java.util.Arrays.toString(f(after)));

        System.out.println("=== Coverage duplicate across batch ===");
        Tensor p2 = torch.tensor(new float[][]{
            {10f, 9f, 8f, 1f, 1f, 1f},
            {8f, 9f, 10f, 1f, 1f, 1f}});   // top3 both -> {0,1,2}
        Tensor y2 = torch.ones(new long[]{2, 6});
        System.out.println("coverage (expect 3/6 = 0.5) -> "
                + java.util.Arrays.toString(f(new LinkPredCoverage(3).compute(p2, y2))));

        System.out.println("=== Diversity dupes ===");
        Tensor p = torch.tensor(new float[][]{{10f, 1f, 9f, 8f, 1f, 1f}}); // top3 -> items 0,2,3
        Tensor y = torch.ones(new long[]{1, 6});
        Tensor cats = torch.tensor(new long[]{0, 1, 2, 0, 1, 2}).to(torch.kLong());
        System.out.println("diversity (expect 2/3) -> "
                + java.util.Arrays.toString(f(new LinkPredDiversity(3, cats).compute(p, y))));
    }
}
