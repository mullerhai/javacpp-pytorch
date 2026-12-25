package org.bytedeco.pytorch.geometric.metrics;

import org.bytedeco.pytorch.c10.*;

import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorIndex;
import org.bytedeco.pytorch.TensorIndexVector;
import org.bytedeco.pytorch.TensorVector;

import static org.bytedeco.pytorch.global.torch.*;

public class LinkPredDiversity extends LinkPredMetric {
    private Tensor itemCategories; // [num_items] 存储每个 Item 的类别 ID

    public LinkPredDiversity(int k, Tensor itemCategories) {
        super(k);
        this.itemCategories = itemCategories;
    }

    @Override
    public Tensor compute(Tensor yPred, Tensor yTrue) {
        // 1. 获取 Top-K 索引 [Batch, K]
        Tensor indices = yPred.topk(k, 1, true, true).get1();

        // 2. 将 Item 索引映射为类别 ID [Batch, K]
        // 使用 index_select 的一维平铺版，然后 reshape 回来
        Tensor recommendedCats = itemCategories.index_select(0, indices.reshape(new long[]{-1})).view(indices.sizes());

        // 3. 计算每个 Batch 内部唯一类别的数量
        // Bug fix: the previous implementation used unique_consecutive() on the
        // *unsorted* category row, which only collapses ADJACENT duplicates — so a
        // row like [0, 2, 0] was counted as 3 distinct categories instead of 2.
        // Sorting first makes unique_consecutive() behave like a true set-size.
        Tensor sortedCats = recommendedCats.sort(1, false).get0();
        TensorVector diversityResults = new TensorVector();
        for (int i = 0; i < sortedCats.size(0); i++) {
            long numUniqueCats = unique_consecutive(
                    sortedCats.index(new TensorIndexVector(new TensorIndex(tensor(i))))).get0().size(0);
            diversityResults.push_back(tensor((double) numUniqueCats / k).to(kFloat()));
        }

        return cat(diversityResults, 0).detach();
    }
}
