/*
 * TensorFold 1:1 企业级复刻 —— 草稿树（tree-structured speculative decoding）。
 *
 * 1:1 对齐上游 zig/src/core/lanes/accept.zig。
 *
 * <p><b>上游的核心概念</b>：TensorFold 的「lane」不是一条链，而是一棵
 * <b>草稿树</b>：每一行（row）可以有自己的父行。行 0 是「待定 token」，
 * 每一行代表一个候选 token，父行决定它在树上的位置。</p>
 *
 * <p>这让投机解码不止是「一条链的连续前缀」，而是可以在一次验证里
 * 同时探索多个分支 —— 这是它比标准链式投机解码更快的关键。</p>
 *
 * <p><b>本实现复刻的四个原语</b>：</p>
 * <ol>
 *   <li>{@code rowParents} —— 构造父行数组（链 = 父行是上一行；树 = 由草稿给定）；</li>
 *   <li>{@code depths} —— 每行的深度（距行 0 的距离），父必须先于子；</li>
 *   <li>{@code acceptPath} —— 沿「目标模型选中且 token 匹配」的路径回溯出接受路径；</li>
 *   <li>{@code sanitizeTree} —— 按预算裁剪树，丢弃孤儿子树与父行越界的节点。</li>
 * </ol>
 */
package org.bytedeco.pytorch.tensorfold.spec;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * TensorFold 草稿树（1:1 对齐上游 {@code lanes/accept.zig}）。
 */
public final class TensorFoldDraftTree {

    /** 父行无效标记。 */
    public static final int NO_PARENT = -1;

    /** 裁剪后的树。 */
    public static final class Tree {
        /** 保留的 token。 */
        public final int[] tokens;
        /** 保留后的父行索引。 */
        public final int[] parents;

        Tree(int[] tokens, int[] parents) {
            this.tokens = tokens;
            this.parents = parents;
        }

        public int size() { return tokens.length; }

        @Override
        public String toString() {
            return "Tree{节点=" + tokens.length + ", token=" + Arrays.toString(tokens)
                    + ", parent=" + Arrays.toString(parents) + '}';
        }
    }

    private TensorFoldDraftTree() {}

    /**
     * 构造每行的父行（对齐上游 {@code rowParents}）。
     *
     * @param rows    行数
     * @param parents 草稿的父行（null = 链式，每行父行是上一行）
     * @return 长度 rows 的父行数组；行 0 的父是 {@link #NO_PARENT}
     */
    public static int[] rowParents(int rows, int[] parents) {
        int[] out = new int[rows];
        for (int r = 0; r < rows; r++) {
            if (r == 0) {
                out[r] = NO_PARENT;
            } else if (parents != null) {
                int q = parents[r - 1];
                out[r] = q < 0 ? 0 : q + 1;
            } else {
                out[r] = r - 1;
            }
        }
        return out;
    }

    /**
     * 每行的深度（距行 0 的距离）—— 对齐上游 {@code depths}。
     *
     * @throws IllegalArgumentException 父行出现在子行之后
     */
    public static int[] depths(int[] parents) {
        int[] out = new int[parents.length];
        for (int row = 0; row < parents.length; row++) {
            int q = parents[row];
            if (q < 0) {
                out[row] = 0;
            } else {
                if (q >= row) {
                    throw new IllegalArgumentException("父行必须先于子行：row=" + row + " parent=" + q);
                }
                out[row] = out[q] + 1;
            }
        }
        return out;
    }

    /** 是否是链（每行的父都是上一行）—— 对齐上游 {@code isChain}。 */
    public static boolean isChain(int[] parents) {
        for (int row = 0; row < parents.length; row++) {
            if (parents[row] != row - 1) return false;
        }
        return true;
    }

    /**
     * 回溯接受路径（对齐上游 {@code acceptPath}）。
     *
     * <p>从行 0 开始，每一步找「父行是当前行、且 token 等于目标模型在该行的选择」
     * 的第一个子行；找不到就停。</p>
     *
     * @param tokens 草稿 token
     * @param parents 父行数组
     * @param picks  目标模型在各行的选择
     * @return 接受路径上的行号
     */
    public static int[] acceptPath(int[] tokens, int[] parents, int[] picks) {
        List<Integer> path = new ArrayList<>();
        path.add(0);
        while (true) {
            int at = path.get(path.size() - 1);
            int want = picks[at];
            int next = -1;
            for (int row = 0; row < parents.length; row++) {
                if (parents[row] == at && tokens[row] == want) {
                    next = row;
                    break;
                }
            }
            if (next < 0) break;
            path.add(next);
        }
        int[] out = new int[path.size()];
        for (int i = 0; i < out.length; i++) out[i] = path.get(i);
        return out;
    }

    /**
     * 目标模型在接受行的父行处的选择（对齐上游 {@code targetPick}）。
     *
     * <p>上游注释：<i>"The reply's token, never the draft's proposal."</i>
     * —— 用目标模型的选择，绝不用草稿的提议。</p>
     */
    public static int targetPick(int[] picks, int[] parents, int row) {
        return picks[parents[row]];
    }

    /**
     * 按预算裁剪树（对齐上游 {@code sanitizeTree}）。
     *
     * <p>丢弃：① 父行越界的节点（{@code q >= i}）；② 父节点已被丢弃的孤儿子树。</p>
     */
    public static Tree sanitizeTree(int[] tokens, int[] parents, int budget) {
        int n = Math.min(budget, Math.min(tokens.length, parents.length));
        int[] kept = new int[n];
        Arrays.fill(kept, -1);
        List<Integer> outT = new ArrayList<>();
        List<Integer> outP = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            int q = parents[i];
            if (q >= 0 && (q >= i || kept[q] < 0)) continue;
            kept[i] = outT.size();
            outT.add(tokens[i]);
            outP.add(q < 0 ? -1 : kept[q]);
        }
        int[] t = new int[outT.size()];
        int[] p = new int[outP.size()];
        for (int i = 0; i < t.length; i++) {
            t[i] = outT.get(i);
            p[i] = outP.get(i);
        }
        return new Tree(t, p);
    }

    /**
     * 一次投机验证的完整结果。
     */
    public static final class VerifyResult {
        /** 接受路径上的行号。 */
        public final int[] path;
        /** 接受路径上的 token（目标模型确认的那些）。 */
        public final int[] acceptedTokens;
        /** 目标模型在终点行的选择（路径外的下一个 token）。 */
        public final int nextToken;

        VerifyResult(int[] path, int[] acceptedTokens, int nextToken) {
            this.path = path;
            this.acceptedTokens = acceptedTokens;
            this.nextToken = nextToken;
        }

        /** 接受的草稿数（不含终点行本身）。 */
        public int acceptedCount() { return Math.max(0, path.length - 1); }

        @Override
        public String toString() {
            return "VerifyResult{路径=" + Arrays.toString(path)
                    + ", 接受=" + acceptedCount() + ", 下一token=" + nextToken + '}';
        }
    }

    /**
     * 执行一次树形验证（对齐上游的 tree 验证语义）。
     *
     * @param draftTokens 草稿 token（按行）
     * @param parents     父行数组（null = 链）
     * @param picks       目标模型在各行的选择
     * @return 验证结果
     */
    public static VerifyResult verify(int[] draftTokens, int[] parents, int[] picks) {
        int[] effParents = parents != null ? parents : rowParents(draftTokens.length, null);
        int[] path = acceptPath(draftTokens, effParents, picks);
        int[] accepted = new int[Math.max(0, path.length - 1)];
        for (int i = 1; i < path.length; i++) {
            accepted[i - 1] = draftTokens[path[i]];
        }
        int end = path[path.length - 1];
        int next = picks[end];
        return new VerifyResult(path, accepted, next);
    }
}
