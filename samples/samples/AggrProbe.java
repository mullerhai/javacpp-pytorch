import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.geometric.aggr.*;
import org.bytedeco.pytorch.geometric.utils.AggrUtils;
import org.bytedeco.pytorch.global.torch;

import java.util.List;

public class AggrProbe {
    static Tensor x, index;
    static long dimSize = 4;

    static void t(String name, org.bytedeco.pytorch.geometric.aggr.Aggregation a) {
        try {
            Tensor o = a.forward(x, index, dimSize);
            System.out.println(name + " OK shape=" + java.util.Arrays.toString(o.shape()));
        } catch (Throwable e) {
            System.out.println(name + " FAILED: " + e.getMessage());
        }
    }

    public static void main(String[] args) {
        x = torch.randn(new long[]{5, 3});
        index = torch.tensor(new long[]{0, 0, 1, 2, 3}).to(torch.kLong());

        t("Sum", new SumAggregation());
        t("Mean", new MeanAggregation());
        t("Max", new MaxAggregation());
        t("Min", new MinAggregation());
        t("Mul", new MulAggregation());
        t("Var", new VarAggregation());
        t("Std", new StdAggregation());
        t("Softmax", new SoftmaxAggregation(3));
        t("Median", new MedianAggregation());
        t("Quantile", new QuantileAggregation(0.5));
        t("PowerMean", new PowerMeanAggregation(3, false));
        t("DegreeScaler", new DegreeScalerAggregation(2.0, List.of("identity", "amplification", "attenuation"), new MeanAggregation()));
        t("Multi", new MultiAggregation(new SumAggregation(), new MeanAggregation()));
        t("Attentional", new AttentionalAggregation(3));
        t("LCM", new LCMAggregation(3, 2));
        t("GraphMultisetTransformer", new GraphMultisetTransformer(3, 3, 2, 2));
        t("SetTransformer", new SetTransformerAggregation(3, 3, 2, 2));
        t("GRU", new GRUAggregation(3, 3));
        t("LSTM", new LSTMAggregation(3, 3));
        t("MLP", new MLPAggregation(3, 3, "mean"));
        t("Sort", new SortAggregation(3));
        t("PatchTransformer", new PatchTransformerAggregation(3, 2, 1));
        t("Set2Set", new Set2Set(3, 2, 1));
    }
}
