import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;

import org.bytedeco.pytorch.jit.*;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * 验证：Java 侧在 tracer 下用 at::sym_size 能否留下 aten::size 节点，
 * 从而让 ONNX 导出时生成 Shape+Gather 动态形状，而不是烘焙常量。
 */
public class ProbeSymSize {

    public static void main(String[] args) throws Exception {
        // 1) 非 trace：at::sym_size 返回具体值
        Tensor x = zeros(new long[]{1, 7, 4});
        SymInt s = torch.__dispatch_sym_size(x, 1);
        System.out.println("非 trace: sym_size(x,1) = " + s.expect_int()
                + "  is_symbolic=" + s.is_symbolic());

        // 2) trace：用 sym_size 构造 view，dump ATen 图看有没有 aten::size
        torch.jit.Tracer tracer = new torch.jit.Tracer();
        Object trace = tracer.trace(new torch.jit.Function() {
            @Override
            public Stack run(Stack stack) {
                Tensor t = stack.get(0).toTensor();
                SymInt b = torch.__dispatch_sym_size(t, 0);
                SymInt s = torch.__dispatch_sym_size(t, 1);
                SymIntVector shape = new SymIntVector();
                shape.put(0, b);
                shape.put(1, s);
                shape.put(2, new SymInt(2L));
                shape.put(3, new SymInt(2L));
                Tensor out = t.view_symint(new SymIntArrayRef(shape));
                Stack res = new Stack();
                res.push_back(out);
                return res;
            }
        });

        System.out.println("=== trace 后的 ATen 图 ===");
        System.out.println(trace.toString());
    }
}
