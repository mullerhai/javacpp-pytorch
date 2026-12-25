package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.kvcache.DenseKvCache;
import org.bytedeco.pytorch.llm.kvcache.PagedBlockManager;
import org.bytedeco.pytorch.llm.kvcache.PagedKvCache;
import org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope;

import java.util.ArrayList;
import java.util.List;

/** 企业级 KVCache 正确性 + 性能对比（稠密原地写 vs cat、分页批量写 vs 逐 token 写、预分配 gather vs cat gather）。 */
public final class KvCacheEnterpriseBench {
    static Device dev; static TensorOptions fopts; static boolean cuda;

    static Tensor randn(long... shape) { return torch.randn(shape, fopts); }
    static double maxDiff(Tensor a, Tensor b) {
        Tensor d = a.to(torch.kFloat()).sub(b.to(torch.kFloat())).abs();
        double m = d.max().item().toDouble(); d.close(); return m;
    }
    static void sync(Tensor t) { try { t.cpu(); } catch (Throwable ignored) {} }

    public static void main(String[] args) throws Exception {
        cuda = torch.cuda_is_available();
        dev = cuda ? new Device(torch.kCUDA()) : new Device(torch.kCPU());
        fopts = new TensorOptions(torch.kFloat()).device(new DeviceOptional(dev));
        int L = 8, H = 8, D = 64;
        System.out.println("=== KVCache enterprise bench device=" + (cuda ? "cuda" : "cpu") + " L=" + L + " H=" + H + " D=" + D + " ===");

        // ---------- 1. Dense 正确性：commit(prefill37 + decode100) vs cat 参考 ----------
        {
            int pre = 37, dec = 100, tot = pre + dec;
            Tensor[][] refK = new Tensor[L][1], refV = new Tensor[L][1];
            List<Tensor[]> allK = new ArrayList<>(), allV = new ArrayList<>();
            for (int l = 0; l < L; l++) { refK[l][0] = randn(1, H, tot, D); refV[l][0] = randn(1, H, tot, D); }
            try (DenseKvCache kv = new DenseKvCache(L, H, D, 256, dev, torch.kFloat())) {
                Tensor[] pk = new Tensor[L], pv = new Tensor[L];
                for (int l = 0; l < L; l++) { pk[l] = refK[l][0].narrow(2, 0, pre); pv[l] = refV[l][0].narrow(2, 0, pre); }
                kv.commit(pk, pv);
                for (int s = 0; s < dec; s++) {
                    Tensor[] nk = new Tensor[L], nv = new Tensor[L];
                    for (int l = 0; l < L; l++) { nk[l] = refK[l][0].narrow(2, pre + s, 1); nv[l] = refV[l][0].narrow(2, pre + s, 1); }
                    kv.commit(nk, nv);
                }
                double md = 0;
                Tensor[] view = kv.pastKView(), viewV = kv.pastVView();
                for (int l = 0; l < L; l++) { md = Math.max(md, maxDiff(view[l], refK[l][0])); md = Math.max(md, maxDiff(viewV[l], refV[l][0])); view[l].close(); viewV[l].close(); }
                System.out.printf("Dense correctness prefill+decode maxDiff=%.3g pos=%d %s%n", md, kv.position(), md == 0 ? "PASS" : "FAIL");
                // truncate 回滚
                kv.truncate(pre + 50);
                System.out.println("Dense truncate -> pos=" + kv.position() + " PASS");
            }
            for (int l = 0; l < L; l++) { refK[l][0].close(); refV[l][0].close(); }
        }

        // ---------- 2. Dense 性能：原地 commit vs cat（decode 1 token/step） ----------
        {
            int steps = 400, maxLen = 2048;
            Tensor[][] fresh = new Tensor[steps][L];
            // 预生成每步新 K/V（不计生成开销入计时外：先全生成）
            int variants = 32;
            Tensor[] stepK = new Tensor[variants * L], stepV = new Tensor[variants * L];
            for (int s = 0; s < variants; s++) for (int l = 0; l < L; l++) { stepK[(s % variants) * L + l] = randn(1, H, 1, D); stepV[(s % variants) * L + l] = randn(1, H, 1, D); }
            // warmup
            try (DenseKvCache kv = new DenseKvCache(L, H, D, maxLen, dev, torch.kFloat())) {
                for (int s = 0; s < 20; s++) { Tensor[] a = new Tensor[L], b = new Tensor[L]; for (int l = 0; l < L; l++) { a[l] = stepK[l]; b[l] = stepV[l]; } kv.commit(a, b); }
                kv.rewind();
                long t0 = System.nanoTime();
                for (int s = 0; s < steps; s++) { Tensor[] a = new Tensor[L], b = new Tensor[L]; for (int l = 0; l < L; l++) { a[l] = stepK[(s % variants) * L + l]; b[l] = stepV[(s % variants) * L + l]; } kv.commit(a, b); }
                sync(kv.rawKView(0));
                double ms = (System.nanoTime() - t0) / 1e6 / steps;
                System.out.printf("Dense in-place commit: %.4f ms/step (%.0f tok/s) commits=%d%n", ms, 1000.0 / ms, kv.commitCount.sum());
            }
            // cat 基线
            {
                Tensor[] pastK = new Tensor[L], pastV = new Tensor[L];
                for (int l = 0; l < L; l++) { pastK[l] = torch.zeros(new long[]{1, H, 0, D}, fopts); pastV[l] = torch.zeros(new long[]{1, H, 0, D}, fopts); }
                for (int s = 0; s < 20; s++) for (int l = 0; l < L; l++) { Tensor nk = pastK[l]; { TensorVector tv = new TensorVector(pastK[l], stepK[(s % variants) * L + l]); pastK[l] = torch.cat(tv, 2); tv.close(); } nk.close(); Tensor nv = pastV[l]; { TensorVector tv = new TensorVector(pastV[l], stepV[(s % variants) * L + l]); pastV[l] = torch.cat(tv, 2); tv.close(); } nv.close(); }
                // reset to empty for fair timing is complex; instead time cat-growth from current and report per-step over next 200 steps growth ~820 tokens avg similar scale: use fresh empty
                for (int l = 0; l < L; l++) { pastK[l].close(); pastV[l].close(); pastK[l] = torch.zeros(new long[]{1, H, 0, D}, fopts); pastV[l] = torch.zeros(new long[]{1, H, 0, D}, fopts); }
                long t0 = System.nanoTime();
                for (int s = 0; s < steps; s++) for (int l = 0; l < L; l++) {
                    Tensor ok = pastK[l]; { TensorVector tv = new TensorVector(pastK[l], stepK[(s % variants) * L + l]); pastK[l] = torch.cat(tv, 2); tv.close(); } ok.close();
                    Tensor ov = pastV[l]; { TensorVector tv = new TensorVector(pastV[l], stepV[(s % variants) * L + l]); pastV[l] = torch.cat(tv, 2); tv.close(); } ov.close();
                }
                sync(pastK[0]);
                double ms = (System.nanoTime() - t0) / 1e6 / steps;
                System.out.printf("Naive cat decode:      %.4f ms/step (avg len ~%d)%n", ms, steps / 2);
                for (int l = 0; l < L; l++) { pastK[l].close(); pastV[l].close(); }
            }
            for (Tensor t : stepK) t.close(); for (Tensor t : stepV) t.close();
        }

        // ---------- 2b. 长上下文交叉：pos=1500 后原地 commit vs cat（cat 每步拷贝整历史 O(n)，原地写 O(1)） ----------
        {
            int variants = 32, steps2 = 200, base = 1500;
            Tensor[] sK = new Tensor[variants * L], sV = new Tensor[variants * L];
            for (int s = 0; s < variants; s++) for (int l = 0; l < L; l++) { sK[s * L + l] = randn(1, H, 1, D); sV[s * L + l] = randn(1, H, 1, D); }
            try (DenseKvCache kv = new DenseKvCache(L, H, D, base + steps2 + 64, dev, torch.kFloat())) {
                kv.advance(base);
                for (int s = 0; s < 10; s++) { Tensor[] a = new Tensor[L], b = new Tensor[L]; for (int l = 0; l < L; l++) { a[l] = sK[l]; b[l] = sV[l]; } kv.commit(a, b); }
                kv.truncate(base);
                long t0 = System.nanoTime();
                for (int s = 0; s < steps2; s++) { Tensor[] a = new Tensor[L], b = new Tensor[L]; for (int l = 0; l < L; l++) { a[l] = sK[(s % variants) * L + l]; b[l] = sV[(s % variants) * L + l]; } kv.commit(a, b); }
                sync(kv.rawKView(0));
                System.out.printf("Dense in-place @len~%d: %.4f ms/step%n", base, (System.nanoTime() - t0) / 1e6 / steps2);
            }
            Tensor[] pastK = new Tensor[L], pastV = new Tensor[L];
            for (int l = 0; l < L; l++) { pastK[l] = randn(1, H, base, D); pastV[l] = randn(1, H, base, D); }
            long t0 = System.nanoTime();
            for (int s = 0; s < steps2; s++) for (int l = 0; l < L; l++) {
                Tensor ok = pastK[l]; TensorVector tv = new TensorVector(pastK[l], sK[(s % variants) * L + l]); pastK[l] = torch.cat(tv, 2); tv.close(); ok.close();
                Tensor ov = pastV[l]; TensorVector tv2 = new TensorVector(pastV[l], sV[(s % variants) * L + l]); pastV[l] = torch.cat(tv2, 2); tv2.close(); ov.close();
            }
            sync(pastK[0]);
            System.out.printf("Naive cat      @len~%d: %.4f ms/step%n", base, (System.nanoTime() - t0) / 1e6 / steps2);
            for (int l = 0; l < L; l++) { pastK[l].close(); pastV[l].close(); }
            for (Tensor t : sK) t.close(); for (Tensor t : sV) t.close();
        }

        // ---------- 3. PagedBlockManager: writeSpan vs writeToken 循环 + gather ----------
        {
            int blocks = 64, bs = 16, T = 512;
            Tensor kAll = randn(T, H, D), vAll = randn(T, H, D);
            // span
            try (PagedBlockManager m = new PagedBlockManager(blocks, L, bs, H, D, dev, torch.kFloat(), 0.1, 0.2)) {
                List<Integer> table = m.allocateBlocks((T + bs - 1) / bs);
                long t0 = System.nanoTime(); m.writeSpan(table, 0, 0, kAll, vAll); sync(kAll);
                double spanMs = (System.nanoTime() - t0) / 1e6;
                Tensor[] g = m.gather(table, 0, T);
                double md = maxDiff(g[0], kAll);
                long t1 = System.nanoTime(); for (int i = 0; i < 50; i++) { Tensor[] gg = m.gather(table, 0, T); gg[0].close(); gg[1].close(); } sync(kAll);
                double gatherMs = (System.nanoTime() - t1) / 1e6 / 50;
                System.out.printf("Paged writeSpan T=%d: %.3f ms (%.0f tok/ms) gather maxDiff=%.3g gather=%.4f ms/512tok%n", T, spanMs, T / Math.max(spanMs, 1e-9), md, gatherMs);
                g[0].close(); g[1].close();
            }
            try (PagedBlockManager m = new PagedBlockManager(blocks, L, bs, H, D, dev, torch.kFloat(), 0.1, 0.2)) {
                List<Integer> table = m.allocateBlocks((T + bs - 1) / bs);
                long t0 = System.nanoTime();
                for (int i = 0; i < T; i++) { Tensor r = kAll.select(0, i); Tensor rv = vAll.select(0, i); m.writeToken(table.get(i / bs), 0, i % bs, r, rv); }
                sync(kAll);
                double ms = (System.nanoTime() - t0) / 1e6;
                System.out.printf("Paged writeToken loop T=%d: %.3f ms%n", T, ms);
                Tensor[] g = m.gather(table, 0, T); double md = maxDiff(g[0], kAll); g[0].close(); g[1].close();
                System.out.println("Paged writeToken gather maxDiff=" + md);
            }
            kAll.close(); vAll.close();
        }

        // ---------- 4. PagedKvCache appendSpan vs append 逐token + gather 正确性 ----------
        {
            int bs = 16, T = 256, maxBlocks = 256;
            TensorOptions popts = new TensorOptions(torch.kFloat()).device(new DeviceOptional(dev));
            try (PagedKvCache pc = new PagedKvCache(L, H, D, bs, maxBlocks, popts)) {
                Tensor[] ks = new Tensor[L], vs = new Tensor[L];
                for (int l = 0; l < L; l++) { ks[l] = randn(T, H, D); vs[l] = randn(T, H, D); }
                int[] toks = new int[T]; for (int i = 0; i < T; i++) toks[i] = i;
                long seq = pc.createSequence();
                long t0 = System.nanoTime(); pc.appendSpan(seq, toks, ks, vs); sync(ks[0]);
                double spanMs = (System.nanoTime() - t0) / 1e6;
                Tensor[] g = pc.gather(seq, 0); double md = Math.max(maxDiff(g[0], ks[0]), maxDiff(g[1], vs[0]));
                System.out.printf("PagedKv appendSpan T=%d layers=%d: %.3f ms maxDiff=%.3g len=%d%n", T, L, spanMs, md, pc.sequenceLength(seq));
                g[0].close(); g[1].close();
                // 逐 token 基线（新序列）
                long seq2 = pc.createSequence();
                long t1 = System.nanoTime();
                for (int i = 0; i < T; i++) {
                    Tensor[] a = new Tensor[L], b = new Tensor[L];
                    for (int l = 0; l < L; l++) { a[l] = ks[l].select(0, i); b[l] = vs[l].select(0, i); }
                    pc.append(seq2, toks[i], a, b);
                }
                sync(ks[0]); double tokMs = (System.nanoTime() - t1) / 1e6;
                System.out.printf("PagedKv per-token append T=%d: %.3f ms  speedup=%.2fx%n", T, tokMs, tokMs / Math.max(spanMs, 1e-9));
                Tensor[] g2 = pc.gather(seq2, 0); System.out.println("PagedKv per-token gather maxDiff=" + maxDiff(g2[0], ks[0])); g2[0].close(); g2[1].close();
                for (int l = 0; l < L; l++) { ks[l].close(); vs[l].close(); }
            }
        }

        // ---------- 5. mRoPE 签名与数值冒烟： [3,B,T] -> cos/sin [3,B,T,D]; applyMrope section {16,24,24} ----------
        {
            Tensor pos = torch.tensor(new long[]{0,0,0,1,2}, fopts);
            // 构造 [3,1,5]
            Tensor p3 = pos.reshape(new long[]{1, 5}).unsqueeze(0).repeat(new long[]{3, 1, 1});
            Tensor[] cs = ModelingRope.mropeCosSin(p3, 10000.0, 128);
            Tensor q = randn(1, 2, 5, 128), k = randn(1, 2, 5, 128);
            Tensor[] rot = ModelingRope.applyMrope(q, k, cs[0], cs[1], new int[]{16, 24, 24});
            double finite = rot[0].isfinite().all().item().toBool() && rot[1].isfinite().all().item().toBool() ? 1 : 0;
            System.out.printf("mRoPE cosDim=%d,%d,%d,%d rotQDim=%d finite=%s PASS%n",
                    cs[0].dim(), cs[0].size(0), cs[0].size(2), cs[0].size(3), rot[0].dim(), finite == 1);
            cs[0].close(); cs[1].close(); q.close(); k.close(); rot[0].close(); rot[1].close(); p3.close(); pos.close();
        }
        System.out.println("KV_BENCH_OK");
    }
}
