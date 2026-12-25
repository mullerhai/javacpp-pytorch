package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;

import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitNode;

/** 探针：确定哪种方式能安全遍历 TorchScript 图节点。 */
public final class GraphIterProbe {

    public static void main(String[] args) throws Exception {
        // 造一个小图
        org.bytedeco.pytorch.jit.Graph g = new org.bytedeco.pytorch.jit.Graph();
        org.bytedeco.pytorch.c10.Symbol kind =
                org.bytedeco.pytorch.c10.Symbol.fromQualString("prim::Constant");
        org.bytedeco.pytorch.jit.JitNode n = g.create(kind, 1L);
        org.bytedeco.pytorch.jit.JitNode n2 = g.create(kind, 1L);
        g.registerOutput(n.output(0));

        System.out.println("=== 方式 A: begin()/end() + 地址比较 + it.increment() ===");
        try {
            org.bytedeco.pytorch.jit.graph_node_list nodes = g.nodes();
            long endAddr = nodes.end().address();
            org.bytedeco.pytorch.jit.graph_node_list_iterator it = nodes.begin();
            int cnt = 0;
            while (it.address() != endAddr && cnt < 20) {
                System.out.println("  it.addr=" + it.address() + " node=" + it.multiply());
                cnt++;
                it.increment();
            }
            System.out.println("  计数=" + cnt);
        } catch (Throwable t) {
            System.out.println("  失败: " + t);
        }

        System.out.println("=== 方式 B: begin()/end() 地址比较 + it = it.increment() ===");
        try {
            org.bytedeco.pytorch.jit.graph_node_list nodes = g.nodes();
            long endAddr = nodes.end().address();
            org.bytedeco.pytorch.jit.graph_node_list_iterator it = nodes.begin();
            int cnt = 0;
            while (it.address() != endAddr && cnt < 20) {
                cnt++;
                it = it.increment();
            }
            System.out.println("  计数=" + cnt);
        } catch (Throwable t) {
            System.out.println("  失败: " + t);
        }

        System.out.println("=== 方式 C: front() + node.next() ===");
        try {
            org.bytedeco.pytorch.jit.graph_node_list nodes = g.nodes();
            JitNode cur = nodes.front();
            int cnt = 0;
            while (cur != null && !cur.isNull() && cnt < 20) {
                System.out.println("  node=" + cur.kind().toQualString().getString());
                cnt++;
                cur = cur.next();
            }
            System.out.println("  计数=" + cnt);
        } catch (Throwable t) {
            System.out.println("  失败: " + t);
        }

        System.out.println("=== 方式 D: nodes.limit() ===");
        try {
            org.bytedeco.pytorch.jit.graph_node_list nodes = g.nodes();
            System.out.println("  limit=" + nodes.limit());
        } catch (Throwable t) {
            System.out.println("  失败: " + t);
        }
    }
}
