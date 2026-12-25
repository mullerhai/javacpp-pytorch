import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.geometric.data.NodeStorage;
import org.bytedeco.pytorch.geometric.metrics.*;
import org.bytedeco.pytorch.global.torch;

public class GeoProbe2 {
    static float[] f(Tensor t) {
        t = t.contiguous();
        org.bytedeco.javacpp.FloatPointer p = t.data_ptr_float();
        float[] out = new float[(int) t.numel()];
        p.get(out);
        return out;
    }
    static String dt(Tensor t) { return t.dtype().toString().contains("Long") ? "Long" : t.dtype().toString(); }

    public static void main(String[] args) {
        // --- Storage.to dtype ---
        System.out.println("=== Storage.to dtype preservation ===");
        try {
            NodeStorage st = new NodeStorage();
            Tensor ei = torch.tensor(new long[]{0, 1, 1, 2}).reshape(new long[]{2, 2}).to(torch.kLong());
            st.put("edge_index", ei);
            Tensor before = (Tensor) st.get("edge_index");
            System.out.println("before = " + before.dtype());
            st.to("cpu");
            Tensor after = (Tensor) st.get("edge_index");
            System.out.println("after  = " + after.dtype());
        } catch (Throwable t) {
            System.out.println("FAILED: " + t);
        }

        // --- Personalization batchSize=1 ---
        System.out.println("=== Personalization batch=1 ===");
        Tensor yPred = torch.tensor(new float[][]{{5f, 4f, 3f}});
        Tensor yTrue = torch.ones(new long[]{1, 3});
        System.out.println("batch=1 -> " + java.util.Arrays.toString(f(new LinkPredPersonalization(2).compute(yPred, yTrue))));
        Tensor yPred2 = torch.tensor(new float[][]{{5f, 4f, 3f}, {1f, 2f, 3f}});
        Tensor yTrue2 = torch.ones(new long[]{2, 3});
        System.out.println("batch=2 -> " + java.util.Arrays.toString(f(new LinkPredPersonalization(2).compute(yPred2, yTrue2))));

        // --- Diversity with unsorted categories (unique_consecutive bug) ---
        System.out.println("=== Diversity: categories NOT contiguous-sorted ===");
        // topk picks items in score order. Force top-3 picks to be items whose categories
        // are [0, 2, 0] -> unique should be 2, but unique_consecutive sees [0,2,0] -> 3 runs
        Tensor p = torch.tensor(new float[][]{
            {10f, 1f, 9f, 1f, 1f, 1f}});   // top3 -> items 0,2,3
        Tensor y = torch.ones(new long[]{1, 6});
        Tensor cats = torch.tensor(new long[]{0, 1, 2, 0, 1, 2}).to(torch.kLong());
        System.out.println("diversity (expect 2/3 = 0.667) -> "
                + java.util.Arrays.toString(f(new LinkPredDiversity(3, cats).compute(p, y))));

        // --- Coverage: unique_consecutive over all recommended indices ---
        System.out.println("=== Coverage across batch (non-contiguous dupes) ===");
        Tensor p2 = torch.tensor(new float[][]{
            {10f, 9f, 8f, 1f, 1f, 1f},
            {1f, 1f, 1f, 10f, 9f, 8f}});   // top3 -> {0,1,2} and {3,4,5}
        Tensor y2 = torch.ones(new long[]{2, 6});
        System.out.println("coverage (expect 6/6 = 1.0) -> "
                + java.util.Arrays.toString(f(new LinkPredCoverage(3).compute(p2, y2))));

        // --- NDCG ideal ordering ---
        System.out.println("=== NDCG ===");
        Tensor np = torch.tensor(new float[][]{{5f, 4f, 3f}});
        Tensor nt = torch.tensor(new float[][]{{1f, 0f, 1f}});
        System.out.println("ndcg -> " + java.util.Arrays.toString(f(new LinkPredNDCG(3).compute(np, nt))));
    }
}
