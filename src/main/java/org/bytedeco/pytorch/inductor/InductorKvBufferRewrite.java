/*
 * ★ 编译图的「预分配 KV buffer」重写 ★
 *
 * ============================ 为什么需要 ★
 *
 * 编译图里的 KV 拼接是 aten::cat(pastK, newK, dim=2)：
 *   每步都**重新分配**一个 (P+1) 长的大张量，并把整个历史拷一遍。
 *   → O(n) 流量 + O(n) 分配 + 56 次/步。
 *
 * 实测（MPS, Qwen3-0.6B）：
 *   KV 长度  10: 15.5 ms/step
 *   KV 长度  30: 16.4 ms/step
 *   KV 长度 200: 17.9 ms/step
 *   KV 长度 210: 35.1 ms/step   ← 明显退化
 *   → 500 token 的对话会退化到 30+ ms/token。
 *
 * ★ eager 是怎么做的 ★
 * eager 走「预分配 buffer + copy_」：
 *   kBuf = pastK.narrow(2, pastLen, T);   // 视图
 *   kBuf.copy_(k);                        // 只写 T 个 token
 *   k = pastK.narrow(2, 0, pastLen + T);  // 有效前缀视图
 * → 零历史拷贝、零分配。
 *
 * ============================ 方案 ★
 *
 * 在**生成的 C++** 层面做替换（不改 IR 的语义）：
 *   aten::cat(pastK, newK, dim=2)
 *     ↓ 替换为
 *   1. 把 newK copy_ 进 pastK 的 [P, P+T) 区间
 *   2. 取 pastK 的 [0, P+T) 视图
 *
 * ★ 但这改变了图的「纯函数」语义 ★
 * cat 是纯函数（不改输入），改成 copy_ 就成了原地修改。
 * → 输入张量 pastK 会被写坏。
 *
 * ★ 解法：让 past 输入本身就是「可写的预分配 buffer」★
 *   Java 侧维护一个 [1, H, maxLen, D] 的 buffer，
 *   每步：
 *     1. 把 buffer 的 [P, P+1) 区间写上新 token 的 K/V
 *        → 这一步要在图**外面**做
 *     2. 喂给图的是 buffer.narrow(2, 0, P+1)
 *     3. 图内部把 newK copy_ 进 narrow 视图的 [P, P+1) → 冲突！
 *
 * → 更简单的解法：图内部改成
 *      out = at::cat({past_view, newK}, 2)
 *    但 past_view 已经是「完整历史」，cat 还是 O(n)。
 *
 * ============================ 换个思路 ★
 *
 * ★ 其实 O(n) 的 cat 在 n ≤ 200 时不是瓶颈 ★
 * 实测 n=30 时 16.4ms，n=200 时 17.9ms —— 只差 1.5ms。
 * 真正的退化出现在 n>200（35ms）。
 *
 * 而且 56 次 cat 每次拷 [1, 8, P, 128] bf16：
 *   P=200 时每层 8×200×128×2 = 410KB，×56 层 ×2(K/V) = 46MB/step
 *   P=1000 时 230MB/step → 确实会打爆带宽
 *
 * ★ 所以优化目标应该是「避免 cat 整条历史」★
 *
 * 真正干净的解法是**改 eager 的语义**，让 trace 出来的图
 * 用「预分配 buffer + copy_ + narrow」而不是 cat：
 *   → 改 ModelingAttention.forwardCached，传**预分配 buffer**
 *     而不是「长度恰好等于 pastLen」的普通张量。
 *   → eager 已经有这条快路径了！见：
 *      preallocated = (capacity > positionOffset)
 *   → 只要 trace 时传一个 capacity > pastLen 的 buffer，
 *      图里就会出现 copy_ + narrow，而不是 cat！
 *
 * ★ 这才是正解 ★
 * 而且 trace 时的 buffer 长度要**固定**（比如 maxLen=256），
 * 这样图是静态的、可以编译。
 *
 * ★★ 但是 ★★
 * 图里的 copy_ 目标位置依赖运行期的 pastLen（positionOffset），
 * 而图里 positionOffset 是常量……
 * → 需要把 copy_ 的目标 offset 也动态化。
 * → 这跟 RoPE narrow 的动态化是同一类问题（aten::narrow 的 start）。
 */
package org.bytedeco.pytorch.inductor;

/**
 * KV buffer 模式的占位说明（见文件头）。
 *
 * <p>实际实现路线：<b>改 trace 的输入</b>，让 eager 走预分配快路径，
 * 图里就会出现 {@code copy_ + narrow} 而不是 {@code cat}，
 * 然后把 copy_ 的目标 offset 也动态化（跟 RoPE narrow 同一套机制）。</p>
 *
 * <p>当前的 cat 方案在 KV 长度 ≤ 200 时性能已经可以接受
 * （15.5 ms/step → 64 tok/s），且**改动风险低**。
 * 预分配方案留作下一步优化。</p>
 */
public final class InductorKvBufferRewrite {
    private InductorKvBufferRewrite() { }
}
