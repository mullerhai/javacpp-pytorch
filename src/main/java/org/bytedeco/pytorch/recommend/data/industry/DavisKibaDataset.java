/*
 * Davis / KIBA drug-target affinity datasets for DeepDTA / MolTrans / DrugBAN.
 *
 * References:
 *   - Davis et al., "Comprehensive analysis of kinase inhibitor selectivity",
 *     Nature Biotech 2011 (Kd affinities)
 *   - Tang et al., "Making sense of large-scale kinase inhibitor bioactivity data
 *     sets" (KIBA score)
 *   - DeepDTA (Öztürk et al., Bioinformatics 2018) popularized these benchmarks
 *
 * Official processed dumps are commonly mirrored with DeepDTA / GraphDTA repos.
 * This loader:
 *   1. Tries DatasetDownloader from known raw mirrors / local cache
 *   2. Falls back to synthetic SMILES-char / AA-token pairs with continuous labels
 *
 * Tensor contract:
 *   drugTokens    [N, Ld] long
 *   proteinTokens [N, Lp] long
 *   affinity      [N] float   (regression target, ALWAYS "higher = stronger binding")
 *
 * Cache: ~/.torchrec-datasets/davis_kiba/
 */
package org.bytedeco.pytorch.recommend.data.industry;

import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.recommend.data.DatasetDownloader;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class DavisKibaDataset {

    public static final int DEFAULT_DRUG_LEN = 64;
    public static final int DEFAULT_PROT_LEN = 128;
    /** SMILES char vocab incl. pad/unk — DeepDTA ~64. */
    public static final int DEFAULT_DRUG_VOCAB = 64;
    /** Amino-acid vocab incl. pad/unk — DeepDTA ~25. */
    public static final int DEFAULT_PROT_VOCAB = 25;

    /**
     * Label scale convention of the raw dataset.
     *
     * <p><b>关键语义（修复说明）</b>：Davis 与 KIBA 的原始标签<b>方向相反</b>：</p>
     * <ul>
     *   <li><b>Davis</b>：标签是解离常数 $K_d$（nM 量纲）。
     *       $K_d$ 越小表示结合越强。所以<b>原始值越小 = 亲和力越强</b>，
     *       与"越大越强"完全相反。</li>
     *   <li><b>KIBA</b>：标签是 KIBA score（$pK_d$ 风格的连续分值），
     *       <b>越大 = 结合越强</b>。</li>
     * </ul>
     *
     * <p>早期版本把 Davis 的 $K_d$ 直接当成"越大越强"的回归目标，
     * 导致模型学到的方向与真实亲和力<b>完全相反</b>——
     * 训练 loss 收敛得很漂亮，但预测的是"越不结合越相似"，
     * 与 DeepDTA / DrugBAN 等模型的公开基准结果无法对齐。</p>
     *
     * <p>现在的处理：所有对外暴露的标签<b>统一归一化到"越大 = 结合越强"</b>。</p>
     */
    public enum LabelScale {
        /** 解离常数 K_d (nM)：越小越强。 */
        KD_INVERSE,
        /** pKd / KIBA score：越大越强。 */
        PKD_DIRECT
    }

    public enum Source { DAVIS, KIBA, AUTO }

    private DavisKibaDataset() {}

    public static final class Split {
        public final Tensor drugTokens;
        public final Tensor proteinTokens;
        public final Tensor affinity;
        public final int drugVocabSize;
        public final int proteinVocabSize;
        public final boolean synthetic;
        public final String name;
        /** 原始 SMILES（用于分组切分，避免 drug/protein 穿越）。 */
        public final String[] drugKeys;
        /** 原始蛋白序列。 */
        public final String[] proteinKeys;

        public Split(Tensor drugTokens, Tensor proteinTokens, Tensor affinity,
                     int drugVocabSize, int proteinVocabSize, boolean synthetic, String name) {
            this(drugTokens, proteinTokens, affinity, drugVocabSize, proteinVocabSize,
                    synthetic, name, null, null);
        }

        public Split(Tensor drugTokens, Tensor proteinTokens, Tensor affinity,
                     int drugVocabSize, int proteinVocabSize, boolean synthetic, String name,
                     String[] drugKeys, String[] proteinKeys) {
            this.drugTokens = drugTokens;
            this.proteinTokens = proteinTokens;
            this.affinity = affinity;
            this.drugVocabSize = drugVocabSize;
            this.proteinVocabSize = proteinVocabSize;
            this.synthetic = synthetic;
            this.name = name;
            this.drugKeys = drugKeys;
            this.proteinKeys = proteinKeys;
        }

        public long size() {
            return drugTokens.size(0);
        }

        /**
         * Train/val/test split.
         *
         * <p><b>修复说明（数据穿越）</b>：早期版本用 {@code Random.shuffle} 对样本
         * 下标做<b>随机切分</b>。这在 DTI 任务里会造成严重的<b>信息泄漏</b>：</p>
         *
         * <p>Davis/KIBA 的样本是 (drug, protein, affinity) 三元组，
         * 同一个药物会与多个靶点配对、同一靶点也会与多个药物配对。
         * 随机切分下，训练集里已经出现过 drug-A 与 protein-X 的配对关系，
         * 测试集里又出现 (drug-A, protein-X) 或 (drug-A, protein-Y)，
         * 模型只需记住"药物-靶点"这张表就能"预测"亲和力，
         * 而不是真的学到结构-活性关系（SAR）。</p>
         *
         * <p>这会导致：</p>
         * <ul>
         *   <li>离线指标虚高（常出现 0.9+ 的 RMSE-相关异常好成绩）；</li>
         *   <li>与文献基准（DeepDTA 论文用 <b>冷启动划分</b>）不可比；</li>
         *   <li>上线完全无效——真实场景要预测的是<b>没见过的新药物/新靶点</b>。</li>
         * </ul>
         *
         * <p><b>修复方案</b>：改为 <b>按 drug / protein 分组切分</b>
         * （grouped / cold-start split）。同一个 drug 的所有样本、
         * 同一个 protein 的所有样本<b>整体</b>落在同一子集里，
         * 保证训练/验证/测试集之间的药物集合与靶点集合<b>互不相交</b>。</p>
         *
         * @param trainRatio 训练集比例
         * @param valRatio   验证集比例
         * @param seed       随机种子（决定分组怎么分配）
         */
        public SubSplits split(float trainRatio, float valRatio, int seed) {
            int n = (int) size();
            if (n == 0) {
                return new SubSplits(select(new int[0], 0, 0), select(new int[0], 0, 0),
                        select(new int[0], 0, 0));
            }
            // ★ 按"组"切分后，三个子集的**样本数**不再等于 n*ratio ★
            //   （组大小不均），所以必须让分组逻辑直接给出三段的边界，
            //   不能再按比例去切下标数组 —— 否则会从某个组的中间切断，
            //   造成同一个 drug / protein 跨集合。
            int[][] bounds = groupedSplitBounds(n, trainRatio, valRatio, seed);
            int[] idx = bounds[0];                       // 全部下标（train→val→test 顺序）
            int tStart = bounds[1][0], tEnd = bounds[1][1];
            int vStart = bounds[1][1], vEnd = bounds[1][2];
            int sStart = bounds[1][2], sEnd = bounds[1][3];
            return new SubSplits(
                    select(idx, tStart, tEnd),
                    select(idx, vStart, vEnd),
                    select(idx, sStart, sEnd));
        }

        /**
         * 计算分组切分后的下标序列。
         *
         * <p><b>修复说明（protein 仍然穿越）</b>：早期实现把 group key 定义成
         * {@code drugKey + "\0" + proteinKey}（联合分组）。
         * 这样虽然保证了「同一个 (drug, protein) 组合」不跨集合，
         * 但<b>同一个 protein 会出现在多个不同的 group 里</b>
         * （因为它会跟不同的 drug 配对），
         * 于是 train/test 的 protein 集合<b>依然相交</b>——
         * 模型照样可以靠"记住这个靶点的通用亲和力"作弊。</p>
         *
         * <p>正确做法是<b>两个维度各自独立分组</b>：
         * 先把所有 drug 分组、再把所有 protein 分组，
         * 然后把 <b>(drug, protein) 组合</b>分配到某个子集时，
         * 要求它所属的 drug 组和 protein 组<b>都在同一个子集</b>。
         * 这等价于对 drug 和 protein 各做一次独立的分组划分，
         * 再求两个划分的<b>公共细化</b>。</p>
         *
         * <p>实现方式：把 drug 和 protein 各自分成若干个"桶"
         * （每个桶是一组同名的 drug / protein），
         * 然后用「联合签名 = drug桶号 + protein桶号」作为最终的 group key。
         * 这样任何一个 drug 或 protein 的所有样本都必然落在同一个组里。</p>
         *
         * <p>若拿不到原始 key（例如纯合成数据），退化为按<b>唯一药物数量</b>切分；
         * 再退化则按样本下标等距切分（此时无从避免穿越，但至少是确定性的）。</p>
         */
        private int[] groupedSplitIndices(int n, float trainRatio, float valRatio, int seed) {
            return groupedSplitBounds(n, trainRatio, valRatio, seed)[0];
        }
        /**
         * 分组切分，返回 {@code [全部下标, train起, train止, val止, test止]}。
         *
         * <p>下标数组的布局是 [train 段][val 段][test 段]，
         * 段的边界按<b>组</b>划定，绝不切开任何一个组。</p>
         *
         * <p><b>★ 为什么必须用「连通分量」而不是「联合签名」★</b>
         * 早期实现试图先给 drug 编号、再给 protein 编号，
         * 然后用 {@code (drug桶, protein桶)} 作为分组键。
         * 但这样<b>同一个 drug 仍然会跨集合</b>：
         * 若 drug-A 落在 drug桶#1，它跟 protein-P1 的组合可能进 train，
         * 跟 protein-P2 的组合却可能进 test ——
         * 两个组合的联合签名不同，于是被分到了不同的组。
         * 结果 test 里依然出现了训练时见过的 drug，
         * 模型照样可以靠"记住这个药物的通用亲和力"作弊。</p>
         *
         * <p>正确做法：把 (drug, protein) 看成<b>二部图</b>，
         * 每个样本是一条边；用并查集求出<b>连通分量</b>，
         * 一个连通分量里的所有 drug / protein / 样本必须整体放进同一个子集。
         * 这样才能同时保证：</p>
         * <ul>
         *   <li>train/test 的 drug 集合不相交 ✓</li>
         *   <li>train/test 的 protein 集合不相交 ✓</li>
         *   <li>同一对 (drug, protein) 的重复样本不跨集合 ✓</li>
         * </ul>
         *
         * <p>这正是 DeepDTA 论文 "cold split" 的语义：
         * 测试集里的药物与靶点对训练集而言都是"新的"。</p>
         */
        private int[][] groupedSplitBounds(int n, float trainRatio, float valRatio, int seed) {
            boolean haveDrug = (drugKeys != null && drugKeys.length == n);
            boolean haveProt = (proteinKeys != null && proteinKeys.length == n);
            if (!haveDrug || !haveProt) {
                // 没有 key：退化为确定性等距切分（无从避免穿越，但至少可复现）
                int[] idx = new int[n];
                for (int i = 0; i < n; i++) idx[i] = i;
                int nTrain = Math.max(1, (int) (n * trainRatio));
                int nVal = Math.max(1, (int) (n * valRatio));
                if (nTrain + nVal >= n) nVal = Math.max(1, (n - nTrain) / 2);
                return new int[][]{idx, {0, nTrain, nTrain + nVal, n}};
            }
            // 1) 并查集：drug 与 protein 各自一个 id 空间，靠样本边连起来
            Map<String, Integer> drugId = new LinkedHashMap<>();
            Map<String, Integer> protId = new LinkedHashMap<>();
            for (int i = 0; i < n; i++) {
                String dk = drugKeys[i] == null ? "" : drugKeys[i];
                String pk = proteinKeys[i] == null ? "" : proteinKeys[i];
                drugId.computeIfAbsent(dk, k -> drugId.size());
                protId.computeIfAbsent(pk, k -> protId.size());
            }
            int nDrugs = drugId.size();
            int nProts = protId.size();
            int[] parent = new int[nDrugs + nProts + 1];
            for (int i = 0; i < parent.length; i++) parent[i] = i;
            for (int i = 0; i < n; i++) {
                String dk = drugKeys[i] == null ? "" : drugKeys[i];
                String pk = proteinKeys[i] == null ? "" : proteinKeys[i];
                int di = drugId.get(dk);
                int pi = protId.get(pk);
                union(parent, di, nDrugs + pi);
            }
            // 2) 每个连通分量 -> 其包含的样本下标
            Map<Integer, List<Integer>> components = new LinkedHashMap<>();
            for (int i = 0; i < n; i++) {
                String dk = drugKeys[i] == null ? "" : drugKeys[i];
                String pk = proteinKeys[i] == null ? "" : proteinKeys[i];
                int di = drugId.get(dk);
                int pi = protId.get(pk);
                int root = find(parent, di);
                components.computeIfAbsent(root, k -> new ArrayList<>()).add(i);
            }
            // 3) 把连通分量贪心地分到 train / val / test（按目标样本数）
            List<List<Integer>> comps = new ArrayList<>(components.values());
            comps.sort((a, b) -> Integer.compare(b.size(), a.size()));
            Random rng = new Random(seed);
            for (int i = comps.size() - 1; i > 0; i--) {
                int j = rng.nextInt(i + 1);
                List<Integer> tmp = comps.get(i);
                comps.set(i, comps.get(j));
                comps.set(j, tmp);
            }
            int targetTrain = (int) Math.round(n * trainRatio);
            int targetVal = (int) Math.round(n * valRatio);
            List<Integer> train = new ArrayList<>();
            List<Integer> val = new ArrayList<>();
            List<Integer> test = new ArrayList<>();
            // 先按体积降序贪心填充 train / val，剩余全部进 test
            for (List<Integer> comp : comps) {
                if (train.size() < targetTrain) {
                    train.addAll(comp);
                } else if (train.size() + val.size() < targetTrain + targetVal) {
                    val.addAll(comp);
                } else {
                    test.addAll(comp);
                }
            }
            // 兜底：三个子集都不能为空（样本太少时至少各留 1 个）
            if (train.isEmpty() && !comps.isEmpty()) train.addAll(comps.get(0));
            if (val.isEmpty() && comps.size() > 1) {
                for (List<Integer> comp : comps) {
                    if (!train.containsAll(comp)) { val.addAll(comp); break; }
                }
            }
            if (test.isEmpty() && comps.size() > 2) {
                for (List<Integer> comp : comps) {
                    if (!train.containsAll(comp) && !val.containsAll(comp)) { test.addAll(comp); break; }
                }
            }
            List<Integer> all = new ArrayList<>(n);
            all.addAll(train);
            all.addAll(val);
            all.addAll(test);
            int[] idx = new int[all.size()];
            for (int i = 0; i < all.size(); i++) idx[i] = all.get(i);
            // ★ 边界按**实际样本数**给出，而不是按 n*ratio ★
            int[] bounds = {0, train.size(), train.size() + val.size(), all.size()};
            return new int[][]{idx, bounds};
        }

        // ---- 并查集（union-find）辅助方法 ----

        private static int find(int[] parent, int x) {
            int root = x;
            while (parent[root] != root) root = parent[root];
            // 路径压缩
            while (parent[x] != root) {
                int next = parent[x];
                parent[x] = root;
                x = next;
            }
            return root;
        }

        private static void union(int[] parent, int a, int b) {
            int ra = find(parent, a);
            int rb = find(parent, b);
            if (ra != rb) parent[rb] = ra;
        }

        private Split select(int[] idx, int from, int to) {
            int m = Math.max(0, to - from);
            long Ld = drugTokens.size(1);
            long Lp = proteinTokens.size(1);
            long[] indexArr = new long[m];
            for (int i = 0; i < m; i++) indexArr[i] = idx[from + i];
            Tensor index = torch.tensor(indexArr, new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long)));
            Tensor dSel = drugTokens.index_select(0L, index);
            Tensor pSel = proteinTokens.index_select(0L, index);
            Tensor aSel = affinity.index_select(0L, index);
            String[] dKeys = null, pKeys = null;
            if (drugKeys != null && drugKeys.length == size()) {
                dKeys = new String[m];
                pKeys = new String[m];
                for (int i = 0; i < m; i++) {
                    dKeys[i] = drugKeys[idx[from + i]];
                    pKeys[i] = (proteinKeys != null && proteinKeys.length == size())
                            ? proteinKeys[idx[from + i]] : null;
                }
            }
            return new Split(dSel, pSel, aSel, drugVocabSize, proteinVocabSize, synthetic, name,
                    dKeys, pKeys);
        }
    }

    public static final class SubSplits {
        public final Split train, val, test;
        public SubSplits(Split train, Split val, Split test) {
            this.train = train; this.val = val; this.test = test;
        }
    }

    public static Split load() {
        return load(Source.AUTO, 4_000, 42);
    }

    public static Split load(Source source, int maxSamples, int seed) {
        System.out.println("============================================================");
        System.out.println("Davis/KIBA Dataset Loading (" + source + ")");
        System.out.println("============================================================");
        File dir = tryLocate(source);
        if (dir != null) {
            try {
                Split s = parseDir(dir, source, maxSamples);
                if (s != null && s.size() > 0) {
                    System.out.println("  [OK] Loaded " + s.size() + " pairs from " + dir);
                    System.out.println("============================================================");
                    return s;
                }
            } catch (Throwable t) {
                System.out.println("  [Warn] parse failed: " + t.getMessage());
            }
        }
        System.out.println("  [Fallback] Synthetic DTI pairs...");
        String name = source == Source.KIBA ? "kiba-synthetic" : "davis-synthetic";
        Split syn = generateSynthetic(maxSamples, seed, name);
        System.out.println("  [OK] Synthetic: " + syn.size());
        System.out.println("============================================================");
        return syn;
    }

    private static File tryLocate(Source source) {
        String env = System.getenv("DTI_DATA_DIR");
        if (env != null && !env.isEmpty()) {
            File f = new File(env);
            if (f.isDirectory()) return f;
        }
        File base = new File(DatasetDownloader.cacheDir(), "davis_kiba");
        if (base.isDirectory()) return base;
        File davis = new File(DatasetDownloader.cacheDir(), "davis");
        if (davis.isDirectory()) return davis;
        File kiba = new File(DatasetDownloader.cacheDir(), "kiba");
        if (kiba.isDirectory()) return kiba;
        System.out.println("  [Info] Place Davis/KIBA CSVs under " + base.getAbsolutePath());
        System.out.println("         Expected columns: drug_smiles,protein_seq,affinity  OR");
        System.out.println("         DeepDTA-style ligands/proteins/Y matrices.");
        System.out.println("         Or set DTI_DATA_DIR.");
        //noinspection ResultOfMethodCallIgnored
        base.mkdirs();
        return null;
    }

    /**
     * Parse simple CSV: smiles,sequence,affinity
     * (header optional).
     */
    private static Split parseDir(File dir, Source source, int maxSamples) throws Exception {
        File csv = null;
        for (String name : new String[]{"pairs.csv", "davis.csv", "kiba.csv", "data.csv"}) {
            File f = new File(dir, name);
            if (f.isFile() && f.length() > 0) { csv = f; break; }
        }
        if (csv == null) return null;

        Map<Character, Integer> drugVocab = defaultDrugVocab();
        Map<Character, Integer> protVocab = defaultProtVocab();
        List<long[]> drugs = new ArrayList<>();
        List<long[]> prots = new ArrayList<>();
        List<Float> affs = new ArrayList<>();
        List<String> drugKeys = new ArrayList<>();
        List<String> protKeys = new ArrayList<>();

        LabelScale scale = source == Source.KIBA ? LabelScale.PKD_DIRECT : LabelScale.KD_INVERSE;

        try (BufferedReader br = new BufferedReader(new FileReader(csv))) {
            String line;
            boolean first = true;
            while ((line = br.readLine()) != null && drugs.size() < maxSamples) {
                if (first) {
                    first = false;
                    if (line.toLowerCase().contains("smiles") || line.toLowerCase().contains("affinity")) {
                        continue; // header
                    }
                }
                String[] p = line.split(",", -1);
                if (p.length < 3) p = line.split("\t", -1);
                if (p.length < 3) continue;
                String smiles = p[0].trim();
                String seq = p[1].trim();
                float y;
                try { y = Float.parseFloat(p[2].trim()); } catch (Exception e) { continue; }
                // ★ 标签方向归一化：统一成"越大 = 结合越强" ★
                y = normalizeAffinity(y, scale);
                drugs.add(encodeChars(smiles, drugVocab, DEFAULT_DRUG_LEN));
                prots.add(encodeChars(seq, protVocab, DEFAULT_PROT_LEN));
                affs.add(y);
                drugKeys.add(smiles);
                protKeys.add(seq);
            }
        }
        if (drugs.isEmpty()) return null;
        return toSplit(drugs, prots, affs, drugVocab.size(), protVocab.size(), false,
                source == Source.KIBA ? "kiba" : "davis", drugKeys, protKeys);
    }

    /**
     * 把原始标签统一到"越大 = 结合越强"。
     *
     * @param raw   原始标签
     * @param scale 原始数据集的标签尺度约定
     * @return 归一化后的亲和力（越大越强）
     */
    public static float normalizeAffinity(float raw, LabelScale scale) {
        if (scale == LabelScale.PKD_DIRECT) {
            return raw;                       // 已经是"越大越强"
        }
        // K_d：越小越强 -> 取负号，方向翻转
        return -raw;
    }

    public static Split generateSynthetic(int numSamples, int seed, String name) {
        Random rng = new Random(seed);
        int n = Math.max(numSamples, 16);
        List<long[]> drugs = new ArrayList<>(n);
        List<long[]> prots = new ArrayList<>(n);
        List<Float> affs = new ArrayList<>(n);
        List<String> drugKeys = new ArrayList<>(n);
        List<String> protKeys = new ArrayList<>(n);
        // 合成少量"唯一药物"，让分组切分有意义
        int nUniqueDrugs = Math.max(4, n / 8);
        for (int i = 0; i < n; i++) {
            long[] d = new long[DEFAULT_DRUG_LEN];
            long[] p = new long[DEFAULT_PROT_LEN];
            int dLen = 8 + rng.nextInt(DEFAULT_DRUG_LEN - 8);
            int pLen = 16 + rng.nextInt(DEFAULT_PROT_LEN - 16);
            for (int t = 0; t < dLen; t++) d[t] = 1 + rng.nextInt(DEFAULT_DRUG_VOCAB - 1);
            for (int t = 0; t < pLen; t++) p[t] = 1 + rng.nextInt(DEFAULT_PROT_VOCAB - 1);
            // affinity correlated with simple hash of tokens for learnable signal
            double s = 0;
            for (int t = 0; t < 8; t++) s += d[t] + p[t];
            float y = (float) (5.0 + (s % 50) / 10.0 + rng.nextGaussian() * 0.1);
            drugs.add(d);
            prots.add(p);
            affs.add(y);
            int drugIdx = i % nUniqueDrugs;
            drugKeys.add("SYN_DRUG_" + drugIdx);
            protKeys.add("SYN_PROT_" + (i % Math.max(2, nUniqueDrugs / 2)));
        }
        return toSplit(drugs, prots, affs, DEFAULT_DRUG_VOCAB, DEFAULT_PROT_VOCAB, true, name,
                drugKeys, protKeys);
    }

    public static Split toSplit(List<long[]> drugs, List<long[]> prots, List<Float> affs,
                                 int dVocab, int pVocab, boolean synthetic, String name) {
        return toSplit(drugs, prots, affs, dVocab, pVocab, synthetic, name, null, null);
    }

    public static Split toSplit(List<long[]> drugs, List<long[]> prots, List<Float> affs,
                                 int dVocab, int pVocab, boolean synthetic, String name,
                                 List<String> drugKeys, List<String> protKeys) {
        int n = drugs.size();
        int Ld = drugs.get(0).length;
        int Lp = prots.get(0).length;
        long[] dFlat = new long[n * Ld];
        long[] pFlat = new long[n * Lp];
        float[] y = new float[n];
        for (int i = 0; i < n; i++) {
            System.arraycopy(drugs.get(i), 0, dFlat, i * Ld, Ld);
            System.arraycopy(prots.get(i), 0, pFlat, i * Lp, Lp);
            y[i] = affs.get(i);
        }
        Tensor dT = torch.tensor(dFlat, optsLong()).view(n, Ld);
        Tensor pT = torch.tensor(pFlat, optsLong()).view(n, Lp);
        Tensor yT = torch.tensor(y, optsFloat());
        String[] dk = null, pk = null;
        if (drugKeys != null && drugKeys.size() == n) {
            dk = drugKeys.toArray(new String[0]);
            pk = protKeys == null ? null : protKeys.toArray(new String[0]);
        }
        return new Split(dT, pT, yT, dVocab, pVocab, synthetic, name, dk, pk);
    }

    private static long[] encodeChars(String s, Map<Character, Integer> vocab, int maxLen) {
        long[] ids = new long[maxLen];
        if (s == null) return ids;
        int i = 0;
        for (int c = 0; c < s.length() && i < maxLen; c++) {
            char ch = s.charAt(c);
            Integer id = vocab.get(ch);
            if (id == null) id = vocab.getOrDefault('?', 1);
            ids[i++] = id;
        }
        return ids;
    }

    private static Map<Character, Integer> defaultDrugVocab() {
        Map<Character, Integer> m = new HashMap<>();
        m.put('\0', 0);
        m.put('?', 1);
        String chars = "#%()+-./0123456789=@ABCDEFGHIKLMNOPRSTUVWXYZ[\\]abcdefgilmnoprstuy";
        for (int i = 0; i < chars.length(); i++) {
            m.putIfAbsent(chars.charAt(i), m.size());
        }
        return m;
    }

    private static Map<Character, Integer> defaultProtVocab() {
        Map<Character, Integer> m = new HashMap<>();
        m.put('\0', 0);
        m.put('?', 1);
        String aa = "ACDEFGHIKLMNPQRSTVWY";
        for (int i = 0; i < aa.length(); i++) {
            m.put(aa.charAt(i), m.size());
        }
        return m;
    }

    private static TensorOptions optsLong() {
        return new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long));
    }

    private static TensorOptions optsFloat() {
        return new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float));
    }
}
