import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.geometric.aggr.*;
import org.bytedeco.pytorch.geometric.metrics.*;
import org.bytedeco.pytorch.global.torch;

public class GeoProbe {
    static void hdr(String s) { System.out.println("\n=== " + s + " ==="); }

    static float[] f(Tensor t) {
        t = t.contiguous();
        org.bytedeco.javacpp.FloatPointer p = t.data_ptr_float();
        float[] out = new float[(int) t.numel()];
        p.get(out);
        return out;
    }

    public static void main(String[] args) throws Exception {
        // --- 1. to_dense_batch / Median aggregation (index dtype of flatIdx) ---
        hdr("to_dense_batch via MedianAggregation");
        try {
            Tensor x = torch.randn(new long[]{4, 3});
            Tensor index = torch.tensor(new long[]{0, 0, 1, 2, 3}).to(torch.kLong());
            MedianAggregation med = new MedianAggregation();
            Tensor out = med.forward(x, index, 4);
            System.out.println("median OK shape=" + java.util.Arrays.toString(out.shape())
                    + " vals=" + java.util.Arrays.toString(f(out)));
        } catch (Throwable t) {
            System.out.println("median FAILED: " + t);
        }

        hdr("QuantileAggregation");
        try {
            Tensor x = torch.randn(new long[]{4, 3});
            Tensor index = torch.tensor(new long[]{0, 0, 1, 2, 3}).to(torch.kLong());
            QuantileAggregation q = new QuantileAggregation(0.5);
            Tensor out = q.forward(x, index, 4);
            System.out.println("quantile OK shape=" + java.util.Arrays.toString(out.shape()));
        } catch (Throwable t) {
            System.out.println("quantile FAILED: " + t);
        }

        // --- 2. AggrUtils.scatter mean/max/min/prod ---
        hdr("AggrUtils.scatter variants");
        try {
            Tensor x = torch.tensor(new float[]{1f, 2f, 3f, 10f, 20f, 30f}).reshape(new long[]{3, 2});
            Tensor index = torch.tensor(new long[]{0, 0, 2}).to(torch.kLong());
            for (String red : new String[]{"sum", "mean", "max", "min", "prod"}) {
                Tensor o = org.bytedeco.pytorch.geometric.utils.AggrUtils.scatter(x, index, 3, red);
                System.out.println(red + " -> " + java.util.Arrays.toString(f(o)));
            }
        } catch (Throwable t) {
            System.out.println("scatter FAILED: " + t);
        }

        // --- 3. Metrics ---
        hdr("LinkPredDiversity / Coverage (unique vs unique_consecutive)");
        try {
            // batch of 2, 6 items; top-2 picks items [0,1] and [1,2] -> distinct cats
            Tensor yPred = torch.tensor(new float[][]{
                {5f, 4f, 3f, 2f, 1f, 0f},
                {0f, 5f, 4f, 3f, 2f, 1f}});
            Tensor yTrue = torch.ones(new long[]{2, 6});
            // categories: item0->cat0, item1->cat1, item2->cat1 ...
            Tensor cats = torch.tensor(new long[]{0, 1, 1, 2, 2, 3}).to(torch.kLong());
            LinkPredDiversity div = new LinkPredDiversity(2, cats);
            Tensor dv = div.compute(yPred, yTrue);
            System.out.println("diversity (expect [1.0, 0.5]) = "
                    + java.util.Arrays.toString(f(dv)));

            LinkPredCoverage cov = new LinkPredCoverage(2);
            Tensor cv = cov.compute(yPred, yTrue);
            // topk: batch0 -> items 0,1 ; batch1 -> items 1,2 -> unique = {0,1,2} = 3 / 6 = 0.5
            System.out.println("coverage (expect 0.5) = "
                    + java.util.Arrays.toString(f(cv)));
        } catch (Throwable t) {
            System.out.println("metrics FAILED: " + t);
        }

        hdr("LinkPredPersonalization batchSize=1");
        try {
            Tensor yPred = torch.tensor(new float[][]{{5f, 4f, 3f}});
            Tensor yTrue = torch.ones(new long[]{1, 3});
            LinkPredPersonalization p = new LinkPredPersonalization(2);
            Tensor pv = p.compute(yPred, yTrue);
            System.out.println("personalization = " + java.util.Arrays.toString(f(pv)));
        } catch (Throwable t) {
            System.out.println("personalization FAILED: " + t);
        }

        // --- 4. Storage.to(device) dtype corruption ---
        hdr("Storage.to dtype preservation");
        try {
            org.bytedeco.pytorch.geometric.data.NodeStorage st =
                new org.bytedeco.pytorch.geometric.data.NodeStorage();
            st.put("edge_index", torch.tensor(new long[]{0, 1}).to(torch.kLong()));
            st.to("cpu");
            Object v = st.get("edge_index");
            System.out.println("edge_index dtype after to(cpu) = " + ((Tensor) v).dtype()
                    + " (expected Long)");
        } catch (Throwable t) {
            System.out.println("storage FAILED: " + t);
        }

        // --- 5. GCNConv smoke ---
        hdr("GCNConv forward");
        try {
            Tensor x = torch.randn(new long[]{5, 4});
            Tensor ei = torch.tensor(new long[]{0, 1, 1, 2, 2, 3, 3, 4, 4, 0}).reshape(new long[]{2, 5});
            org.bytedeco.pytorch.geometric.nn.conv.GCNConv gcn = new org.bytedeco.pytorch.geometric.nn.conv.GCNConv(4, 8);
            Tensor o = gcn.forward(x, ei);
            System.out.println("gcn OK shape=" + java.util.Arrays.toString(o.shape()));
        } catch (Throwable t) {
            System.out.println("gcn FAILED: " + t);
        }

        hdr("GATConv forward");
        try {
            Tensor x = torch.randn(new long[]{5, 4});
            Tensor ei = torch.tensor(new long[]{0, 1, 1, 2, 2, 3, 3, 4, 4, 0}).reshape(new long[]{2, 5});
            org.bytedeco.pytorch.geometric.nn.conv.GATConv gat =
                new org.bytedeco.pytorch.geometric.nn.conv.GATConv(4, 8, 2, true, 0.2);
            Tensor o = gat.forward(x, ei);
            System.out.println("gat OK shape=" + java.util.Arrays.toString(o.shape()));
        } catch (Throwable t) {
            System.out.println("gat FAILED: " + t);
        }
    }
}
