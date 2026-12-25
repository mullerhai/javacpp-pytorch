import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.geometric.metrics.*;
import org.bytedeco.pytorch.geometric.data.NodeStorage;
import org.bytedeco.pytorch.global.torch;

public class GeoVerify {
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
        st.put("edge_index", torch.tensor(new long[]{0, 1, 1, 2}).reshape(new long[]{2, 2}).to(torch.kLong()));
        st.to("cpu");
        Tensor after = (Tensor) st.get("edge_index");
        System.out.println("scalar_type after = " + after.scalar_type() + " (expect Long)");
        System.out.println("values = " + java.util.Arrays.toString(f(after)) + " (expect [0,1,1,2])");

        System.out.println("=== Coverage ===");
        Tensor p2 = torch.tensor(new float[][]{
            {10f, 9f, 8f, 1f, 1f, 1f},
            {8f, 9f, 10f, 1f, 1f, 1f}});
        Tensor y2 = torch.ones(new long[]{2, 6});
        System.out.println("coverage (expect 0.5) = " + java.util.Arrays.toString(f(new LinkPredCoverage(3).compute(p2, y2))));

        System.out.println("=== Diversity ===");
        Tensor p = torch.tensor(new float[][]{{10f, 1f, 9f, 8f, 1f, 1f}});
        Tensor y = torch.ones(new long[]{1, 6});
        Tensor cats = torch.tensor(new long[]{0, 1, 2, 0, 1, 2}).to(torch.kLong());
        System.out.println("diversity (expect 0.667) = " + java.util.Arrays.toString(f(new LinkPredDiversity(3, cats).compute(p, y))));

        System.out.println("=== Personalization batch=1 ===");
        Tensor yPred = torch.tensor(new float[][]{{5f, 4f, 3f}});
        Tensor yTrue = torch.ones(new long[]{1, 3});
        System.out.println("batch=1 (expect 1.0) = " + java.util.Arrays.toString(f(new LinkPredPersonalization(2).compute(yPred, yTrue))));
        Tensor yPred2 = torch.tensor(new float[][]{{5f, 4f, 3f}, {1f, 2f, 3f}});
        Tensor yTrue2 = torch.ones(new long[]{2, 3});
        System.out.println("batch=2 (expect 0.5) = " + java.util.Arrays.toString(f(new LinkPredPersonalization(2).compute(yPred2, yTrue2))));
    }
}
