package org.bytedeco.pytorch.geometric.metrics;

import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.T_TensorTensor_T;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.geometric.metrics.*;

import java.util.Map;

import static org.bytedeco.pytorch.global.torch.*;

public class LinkPredCoverage extends LinkPredMetric {
    public LinkPredCoverage(int k) { super(k); }

    @Override
    public Tensor compute(Tensor yPred, Tensor yTrue) {
        // 获取 Top-K 的索引
        T_TensorTensor_T topk = yPred.topk(k, 1, true, true);
        Tensor indices = topk.get1(); // [Batch, K]

        // Bug fix: the previous implementation used unique_consecutive(), which only
        // collapses *adjacent* duplicates. The flattened top-k indices across a batch
        // are NOT sorted, so repeated items were counted multiple times and the
        // coverage ratio was inflated. sort() + unique_consecutive() yields the true
        // set of distinct recommended items.
        Tensor sorted = indices.reshape(new long[]{-1}).sort().get0();
        Tensor uniqueRecommended = unique_consecutive(sorted).get0();
        long numUnique = uniqueRecommended.size(0);
        long totalItems = yPred.size(1);

        // Coverage 是一个全局指标，这里返回一个标量 Tensor
        return tensor((double) numUnique / totalItems).to(kFloat()).detach();
    }
}
