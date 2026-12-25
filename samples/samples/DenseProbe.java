import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

public class DenseProbe {
    public static void main(String[] args) {
        Tensor x = torch.randn(new long[]{5, 3});
        Tensor index = torch.tensor(new long[]{0, 0, 1, 2, 3}).to(torch.kLong());
        long dimSize = 4;
        long numEdges = x.size(0);
        long numFeatures = x.size(1);

        try {
            Tensor lengths = torch.zeros(new long[]{dimSize}, index.options()
                .dtype(new ScalarTypeOptional(torch.ScalarType.Float)))
                .index_add_(0, index, torch.ones(new long[]{numEdges}, index.options()
                    .dtype(new ScalarTypeOptional(torch.ScalarType.Float))));
            lengths = lengths.to(torch.ScalarType.Long);
            long maxDeg = lengths.max().item().toLong();
            System.out.println("maxDeg=" + maxDeg);

            var sortRet = torch.sort(index);
            Tensor perm = sortRet.get1();
            Tensor sortedIndex = sortRet.get0();

            Tensor endPos = torch.cumsum(lengths, 0);
            Tensor startPos = torch.cat(new TensorVector(
                    torch.zeros(new long[]{1}, lengths.options()),
                    endPos.slice(0, new LongOptional(0), new LongOptional(dimSize - 1), 1L)), 0);
            System.out.println("startPos=" + startPos + " shape=" + java.util.Arrays.toString(startPos.shape()));

            Tensor edgeStartPos = startPos.index_select(0, sortedIndex);
            Tensor range = torch.arange(new Scalar(numEdges), index.options());
            System.out.println("range dtype=" + range.dtype());
            Tensor innerIdx = range.sub(edgeStartPos);
            System.out.println("innerIdx=" + innerIdx + " dtype=" + innerIdx.dtype());

            Tensor flatIdx = sortedIndex.mul(new Scalar(maxDeg)).add(innerIdx);
            System.out.println("flatIdx=" + flatIdx + " dtype=" + flatIdx.dtype());

            Tensor sortedX = x.index_select(0, perm);
            Tensor dense = torch.full(new long[]{dimSize, maxDeg, numFeatures},
                new Scalar(Float.NaN), x.options());
            Tensor denseFlat = dense.view(dimSize * maxDeg, numFeatures);
            System.out.println("--- index_copy_ with raw flatIdx ---");
            try {
                denseFlat.index_copy_(0, flatIdx, sortedX);
                System.out.println("raw OK");
            } catch (Throwable t) {
                System.out.println("raw FAILED: " + t.getMessage());
            }
            System.out.println("--- index_copy_ with long flatIdx ---");
            try {
                denseFlat.index_copy_(0, flatIdx.to(torch.kLong()), sortedX);
                System.out.println("long OK");
            } catch (Throwable t) {
                System.out.println("long FAILED: " + t.getMessage());
            }
        } catch (Throwable t) {
            System.out.println("FAILED: " + t.getMessage());
        }
    }
}
