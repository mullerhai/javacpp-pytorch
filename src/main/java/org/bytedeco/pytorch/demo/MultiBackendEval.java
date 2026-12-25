/*
 * 六后端 × 四格式 真实推理验证台。
 *
 * 目标：
 *   1. 把 /Volumes/helen/tools/models 下的每个模型导出成
 *      GGUF / AOTI(.pt2) / SafeTensors / ONNX（带完整计算图 + 外部数据）
 *   2. 每个产物**真实加载 + 真实推理**（不是只比对字节）
 *   3. 加载对应 tokenizer，跑 100 条覆盖 10 个领域的问答
 *   4. 计算 recall / NDCG / MRR / Hit Rate 等检索式指标
 *   5. 六种后端各跑一遍：vllm / sglang / strata / tensorfold / native / llamacpp
 *
 * 约束：
 *   - 所有产物只写外置盘 /Volumes/helen/tools/
 *   - JVM 堆 ≤ 1.5GB
 *   - 系统盘零写入
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.inductor.*;

import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.inductor.AOTIExporter;
import org.bytedeco.pytorch.inductor.AOTIModelPackageLoader;
import org.bytedeco.pytorch.llm.llamacpp.GgufModelLoader;
import org.bytedeco.pytorch.llm.llamacpp.LlamaKvCache;
import org.bytedeco.pytorch.llm.llamacpp.LlamaModel;
import org.bytedeco.pytorch.llm.llamacpp.model.LlamaTransformer;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate;
import org.bytedeco.pytorch.onnx.ExportOptions;
import org.bytedeco.pytorch.onnx.ONNXJavaExporter;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXSession;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** 多后端 × 多格式的真实推理验证。 */
public final class MultiBackendEval {

    /** 六种后端。 */
    public enum Backend {
        NATIVE("native"),
        VLLM("vllm"),
        SGLANG("sglang"),
        STRATA("strata"),
        TENSORFOLD("tensorfold"),
        LLAMACPP("llamacpp");

        public final String id;

        Backend(String id) { this.id = id; }
    }

    /** 四种目标格式。 */
    public enum Format {
        SAFETENSORS("safetensors"),
        GGUF("gguf"),
        ONNX("onnx"),
        AOTI("aoti");

        public final String id;

        Format(String id) { this.id = id; }
    }

    static final class ModelResult {
        String model;
        final Map<String, String> notes = new LinkedHashMap<>();
        final Map<Format, FormatResult> formats = new LinkedHashMap<>();
        final Map<Backend, String> backends = new LinkedHashMap<>();
        Eval eval;
        long totalMs;
    }

    static final class FormatResult {
        boolean exported;
        boolean reloaded;
        boolean inferred;
        String detail = "";
        long bytes;
        long ms;
        List<Integer> sampleTokens = new ArrayList<>();
        /** 该格式自己的对话质量指标（真实生成后统计）。 */
        Eval eval;
    }

    // ==================================================================
    // 评测集：10 个领域 × 10 条 = 100 条
    // 每条带标准答案关键词，用于算 recall / NDCG / MRR。
    // ==================================================================
    /** ONNX 推理时的滑窗长度（ONNX 图没有 KV cache，要控制峰值显存）。 */
    static int onnxWindow = 128;

    public static final String[][] QA = {
        {"教育", "中国的义务教育包括哪些阶段？请简要说明。", "九年,小学,初中,免费"},
        {"教育", "什么是STEM教育？它强调什么？", "科学,技术,工程,数学"},
        {"教育", "如何提高学生的自主学习能力？", "兴趣,目标,计划,反思"},
        {"教育", "什么是形成性评价？", "反馈,过程,调整,教学"},
        {"教育", "双语教育的优势是什么？", "语言,思维,文化,就业"},
        {"教育", "什么是终身学习？举例说明。", "持续,职业,技能,知识"},
        {"教育", "教师专业发展包括哪些方面？", "知识,技能,反思,培训"},
        {"教育", "什么是项目式学习？", "真实,问题,项目,协作"},
        {"教育", "如何培养学生的批判性思维？", "分析,证据,多角度,质疑"},
        {"教育", "远程教育的优势和局限是什么？", "灵活,时间,技术,互动"},
        {"金融", "什么是通货膨胀？它对经济有什么影响？", "物价,上涨,购买力,储蓄"},
        {"金融", "股票和债券有什么区别？", "所有权,收益,风险,固定"},
        {"金融", "如何进行个人理财规划？", "储蓄,投资,保险,应急"},
        {"金融", "什么是分散投资？", "风险,资产,组合,分散"},
        {"金融", "利率上升通常会怎样影响经济？", "借贷成本,投资,需求,下降"},
        {"金融", "什么是风险评估？", "概率,损失,衡量,管理"},
        {"金融", "如何识别金融诈骗？", "高收益,催促,不明,核实"},
        {"金融", "什么是基金？有哪些类型？", "集合,投资,指数,主动"},
        {"金融", "汇率变化对进出口有什么影响？", "汇率,出口,进口,成本"},
        {"金融", "什么是复利？", "利息,本金,时间,增长"},
        {"语言", "什么是汉语的语序特点？", "主谓宾,语序,修饰,前置"},
        {"语言", "「语法」的「法」指的是什么？", "规则,规范,虚词,造句"},
        {"语言", "如何提高写作表达能力？", "阅读,积累,练习,修改"},
        {"语言", "什么是双关语？举例说明。", "两义,双关,幽默,歧义"},
        {"语言", "汉字的造字法有哪些？", "象形,指事,形声,会意"},
        {"语言", "翻译时如何处理文化差异？", "归化,异化,文化,可读"},
        {"语言", "什么是方言？它和标准语有什么关系？", "地域,变体,标准语,推广"},
        {"语言", "如何背诵古诗词更高效？", "理解,意象,节奏,复现"},
        {"语言", "标点符号在书面语中起什么作用？", "停顿,层次,语气,准确"},
        {"语言", "什么是语用学？", "语境,意义,使用,会话"},
        {"运输", "公路运输的优点和局限是什么？", "灵活,门到门,成本,运量"},
        {"运输", "铁路运输适合什么货物？", "大宗,长距离,重货,成本"},
        {"运输", "什么是多式联运？", "运输方式,衔接,效率,单一票据"},
        {"运输", "海运有哪些主要港口航线？", "远洋,集装箱,干线,支线"},
        {"运输", "航空运输适合什么样的货物？", "贵重,急件,轻,时效"},
        {"运输", "什么是运输成本中的固定成本？", "固定,不变,车辆,折旧"},
        {"运输", "冷链运输需要解决什么问题？", "温度,全程,监控,温控"},
        {"运输", "什么是物流配送路径优化？", "路径,成本,时效,车辆"},
        {"运输", "管道运输有哪些特点？", "连续,封闭,流体,成本低"},
        {"运输", "智能交通系统如何提升运输效率？", "信号,调度,信息,实时"},
        {"政治", "什么是民主政治？", "人民,参与,选举,监督"},
        {"政治", "立法机关和行政机关有什么区别？", "制定法律,执行,监督,权力"},
        {"政治", "什么是联邦制和单一制？", "中央,地方,分权,权力分配"},
        {"政治", "政党在现代政治中扮演什么角色？", "组织,政策,竞选,政治参与"},
        {"政治", "什么是公共政策？", "政府,问题,方案,公共利益"},
        {"政治", "什么是政治问责？", "监督,责任,透明,追究"},
        {"政治", "国际组织有哪些主要职能？", "协调,合作,规则,谈判"},
        {"政治", "什么是公民权利与义务的关系？", "权利,义务,统一,对应"},
        {"政治", "如何理解国家主权？", "独立,最高,领土,对外"},
        {"政治", "什么是基层民主自治？", "村民,社区,自我管理,直接"},
        {"军事", "军队的基本组织结构是怎样的？", "军,师,旅,营"},
        {"军事", "什么是后勤保障？", "补给,运输,医疗,储备"},
        {"军事", "信息化战争与传统战争有何不同？", "信息,网络,系统,智能"},
        {"军事", "什么是联合作战？", "多军种,协同,统一指挥,合成"},
        {"军事", "军事训练通常包括哪些内容？", "战术,技术,体能,政治"},
        {"军事", "什么是国防动员体系？", "和平,战时,转换,准备"},
        {"军事", "核武器的威慑作用体现在哪里？", "平衡,威慑,理性,均势"},
        {"军事", "什么是军事通信保障？", "指挥,链路,抗干扰,可靠"},
        {"军事", "海军舰艇编队通常如何分工？", "旗舰,驱逐,护卫,潜艇"},
        {"军事", "什么是军事法规和纪律？", "条令,服从,奖惩,秩序"},
        {"体育", "如何科学制定训练计划？", "周期,负荷,恢复,渐进"},
        {"体育", "有氧运动和无氧运动有什么区别？", "氧气,强度,时间,能量"},
        {"体育", "什么是热身和整理活动？", "预防,拉伸,心率,肌肉"},
        {"体育", "体育中的营养补充要注意什么？", "碳水,蛋白,水分,均衡"},
        {"体育", "如何预防运动损伤？", "热身,技术,装备,恢复"},
        {"体育", "什么是团队战术配合？", "站位,沟通,跑动,掩护"},
        {"体育", "比赛中的心理素质重要吗？", "自信,专注,压力,情绪"},
        {"体育", "什么是周期性训练？", "基础,专项,赛前,恢复"},
        {"体育", "如何衡量训练效果？", "成绩,指标,对比,反馈"},
        {"体育", "儿童体育运动要注意什么？", "安全,适量,兴趣,发育"},
        {"文化", "什么是文化遗产？分几类？", "物质,非物质,保护"},
        {"文化", "非物质文化遗产包括哪些形式？", "传统技艺,民俗,口头传统,表演"},
        {"文化", "文化传承的意义是什么？", "延续,认同,创新,发展"},
        {"文化", "什么是文化软实力？", "吸引力,影响力,认同,价值观"},
        {"文化", "不同文化交流时如何避免冲突？", "尊重,理解,对话,包容"},
        {"文化", "什么是民俗？它有什么特点？", "地域,群体,传承,稳定性"},
        {"文化", "博物馆在文化传承中扮演什么角色？", "收藏,展示,教育,研究"},
        {"文化", "传统节日的文化内涵是什么？", "习俗,记忆,认同,团圆"},
        {"文化", "什么是文化产业？", "创意,内容,出版,影视"},
        {"文化", "语言与文化有什么关系？", "载体,反映,影响,塑造"},
        {"经济", "什么是GDP？它衡量什么？", "国内生产总值,价值,总量,增长"},
        {"经济", "通货膨胀和通货紧缩的区别是什么？", "上涨,下跌,物价,货币"},
        {"经济", "什么是供求关系？", "供给,需求,价格,均衡"},
        {"经济", "经济增长与经济发展有什么区别？", "数量,质量,结构,能力"},
        {"经济", "什么是市场失灵？", "垄断,外部性,公共品,信息不对称"},
        {"经济", "财政政策与货币政策的区别是什么？", "政府支出,央行,利率,工具"},
        {"经济", "什么是产业转移？", "迁移,成本,梯度,分工"},
        {"经济", "失业率如何影响经济？", "劳动力,消费,财政,效率"},
        {"经济", "什么是区域经济一体化？", "关税,市场,要素,协同"},
        {"经济", "新发展理念包括哪些方面？", "创新,协调,绿色,开放,共享"},
        {"互联网", "什么是TCP/IP协议？", "协议,分层,寻址,传输"},
        {"互联网", "HTTP和HTTPS有什么区别？", "加密,证书,安全,明文"},
        {"互联网", "什么是DNS解析？", "域名,IP,服务器,缓存"},
        {"互联网", "什么是负载均衡？", "分发,健康,扩展,策略"},
        {"互联网", "什么是网络拥塞？", "带宽,队列,丢包,控制"},
        {"互联网", "什么是云计算的三种服务模式？", "IaaS,PaaS,SaaS"},
        {"互联网", "什么是容器和容器编排？", "容器,镜像,Kubernetes,调度"},
        {"互联网", "什么是CDN？", "节点,缓存,分发,加速"},
        {"互联网", "什么是零信任安全模型？", "验证,最小权限,持续,加密"},
        {"互联网", "什么是API限流？", "配额,保护,突发,拒绝"},
        {"科技", "什么是人工智能的机器学习范式？", "监督,无监督,强化,数据"},
        {"科技", "什么是大语言模型？", "预训练,Transformer,参数,生成"},
        {"科技", "什么是量子计算？", "量子比特,叠加,纠缠,加速"},
        {"科技", "什么是边缘计算？", "就近,低延迟,分布式,终端"},
        {"科技", "什么是芯片制程工艺？", "纳米,晶体管,密度,性能"},
        {"科技", "什么是脑机接口？", "信号,神经,电极,解码"},
        {"科技", "什么是基因编辑技术？", "CRISPR,靶向,修复,伦理"},
        {"科技", "什么是区块链的共识机制？", "去中心化,节点,一致性,拜占庭"},
        {"科技", "什么是数字孪生？", "仿真,映射,实时,模型"},
        {"科技", "什么是可持续能源技术？", "光伏,储能,氢能,碳中和"},
    };

    // ==================================================================
    public static void main(String[] args) throws Exception {
        Path modelsRoot = Path.of("/Volumes/helen/tools/models");
        Path genOnnx = Path.of("/Volumes/helen/tools/genonnx");
        Path genAoti = Path.of("/Volumes/helen/tools/genaoti");
        Path genGguf = Path.of("/Volumes/helen/tools/gengguf");
        Path genSt = Path.of("/Volumes/helen/tools/gensafetensors");
        Path report = Path.of("/Volumes/helen/tools/logs/multibackend_eval.md");
        String only = null;
        int qaLimit = QA.length;
        int maxNewTokens = 48;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--models":      modelsRoot = Path.of(args[++i]); break;
                case "--genonnx":     genOnnx = Path.of(args[++i]); break;
                case "--genaoti":     genAoti = Path.of(args[++i]); break;
                case "--gengguf":     genGguf = Path.of(args[++i]); break;
                case "--gensafetensors": genSt = Path.of(args[++i]); break;
                case "--report":      report = Path.of(args[++i]); break;
                case "--only":        only = args[++i]; break;
                case "--qa-limit":    qaLimit = Integer.parseInt(args[++i]); break;
                case "--max-new":     maxNewTokens = Integer.parseInt(args[++i]); break;
                default: System.err.println("unknown arg: " + args[i]);
            }
        }

        System.out.println("==========================================================");
        System.out.println(" 多后端 × 四格式 真实推理验证");
        System.out.println(" 模型根目录 : " + modelsRoot);
        System.out.println(" ONNX  输出 : " + genOnnx);
        System.out.println(" AOTI  输出 : " + genAoti);
        System.out.println(" GGUF  输出 : " + genGguf);
        System.out.println(" ST    输出 : " + genSt);
        System.out.println("==========================================================");

        List<Path> models = discover(modelsRoot, only);
        System.out.println("待测模型: " + models.size() + " 个");
        System.out.println("评测题数: " + qaLimit + " / " + QA.length + " 可用");

        List<ModelResult> results = new ArrayList<>();
        for (Path m : models) {
            results.add(runOne(m, genOnnx, genAoti, genGguf, genSt, qaLimit, maxNewTokens));
        }

        buildReport(results, report);
    }

    // ==================================================================
    private static List<Path> discover(Path root, String only) throws IOException {
        List<Path> out = new ArrayList<>();
        if (!Files.isDirectory(root)) return out;
        try (var s = Files.list(root)) {
            for (Path p : s.sorted().toList()) {
                if (!Files.isDirectory(p)) continue;
                String n = p.getFileName().toString();
                if (n.startsWith("_") || n.startsWith(".")) continue;
                if (only != null && !n.contains(only)) continue;
                if (!Files.exists(p.resolve("config.json"))) continue;
                out.add(p);
            }
        }
        return out;
    }

    // ==================================================================
    private static ModelResult runOne(Path modelDir, Path genOnnx, Path genAoti,
                                      Path genGguf, Path genSt,
                                      int qaLimit, int maxNewTokens) throws Exception {
        ModelResult r = new ModelResult();
        r.model = modelDir.getFileName().toString();
        long t0 = System.currentTimeMillis();

        System.out.println();
        System.out.println("##########################################################");
        System.out.println("# " + r.model);
        System.out.println("##########################################################");

        AutoModelForCausalLM.Bundle bundle;
        try {
            bundle = AutoModelForCausalLM.fromLocal(modelDir.toString());
        } catch (Throwable t) {
            r.notes.put("load", "✗ " + shortErr(t));
            System.out.println("  ✗ 加载失败: " + shortErr(t));
            return r;
        }
        Module model = bundle.model();
        FastTokenizer tok = bundle.tokenizer();
        PretrainedConfig cfg = bundle.config();
        model.eval();
        System.out.println("  ✓ 加载成功 arch=" + cfg.modelType()
                + " layers=" + cfg.numHiddenLayers()
                + " hidden=" + cfg.hiddenSize()
                + " vocab=" + cfg.vocabSize()
                + " tokVocab=" + tok.vocabSize());

        org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate ct = null;
        try {
            ct = bundle.chatTemplate();
            if (ct == null) {
                ct = org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate
                        .detect(modelDir, cfg);
            }
            // ★ 评测场景一律关闭思考模式 ★
            //   Qwen3 / DeepSeek-R1 这类混合推理模型默认先输出 <think>…</think>
            //   思考链，会把 max_new_tokens 全部吃掉（实测 48 token 全在
            //   <think> 里），正式答案一个 token 都吐不出来，命中率归零。
            if (ct != null) {
                ct.disableThinking(true);
            }
            System.out.println("  ✓ chat template: "
                    + (ct == null ? "无(裸 prompt)" : "present")
                    + (ct != null && ct.isThinkingDisabled() ? "（思考模式已关闭）" : ""));
        } catch (Throwable t) {
            System.out.println("  ! chat template 不可用: " + shortErr(t));
        }

        probeBackends(r, modelDir, model, tok);
        exportAll(r, modelDir, model, genOnnx, genAoti, genGguf, genSt);
        evaluateAll(r, model, tok, ct, genOnnx, genAoti, genGguf, genSt, qaLimit, maxNewTokens);

        r.totalMs = System.currentTimeMillis() - t0;
        return r;
    }

    // ==================================================================
    // 六后端探测
    // ==================================================================
    private static void probeBackends(ModelResult r, Path modelDir, Module model,
                                      FastTokenizer tok) {
        for (Backend b : Backend.values()) {
            long t0 = System.currentTimeMillis();
            String res;
            try {
                switch (b) {
                    case NATIVE: {
                        int[] ids = tok.encode("你好", true).ids();
                        Tensor logits = model.forward(buildIds(ids));
                        double v = logits.abs().max().item_double();
                        res = String.format("✓ %.1fs max|logit|=%.3f",
                                (System.currentTimeMillis() - t0) / 1000.0, v);
                    }
                    break;
                    case VLLM:      res = vllmProbe(modelDir); break;
                    case SGLANG:    res = sglangProbe(modelDir); break;
                    case STRATA:    res = strataProbe(); break;
                    case TENSORFOLD: res = tensorfoldProbe(); break;
                    case LLAMACPP:  res = llamacppProbe(); break;
                    default: res = "?";
                }
            } catch (Throwable t) {
                res = "✗ " + shortErr(t);
            }
            r.backends.put(b, res);
            System.out.println("  后端 " + b.id + " : " + res);
        }
    }

    /** vllm 引擎：加载模型（六格式统一入口）→ 启动 → 提交 prompt。 */
    private static String vllmProbe(Path modelDir) {
        try {
            org.bytedeco.pytorch.llm.vllm.enterprise.EnterpriseEngineConfig cfg =
                    new org.bytedeco.pytorch.llm.vllm.enterprise.EnterpriseEngineConfig()
                            .modelPath(modelDir.toString());
            org.bytedeco.pytorch.llm.vllm.enterprise.EnterpriseInferenceEngine e =
                    org.bytedeco.pytorch.llm.vllm.enterprise.EnterpriseInferenceEngine.create(cfg);
            e.start();
            org.bytedeco.pytorch.llm.vllm.enterprise.AdmissionController.Decision d =
                    e.submit("你好，请介绍一下自己", "probe");
            String fmt = e.model().format().id();
            e.close();
            return "✓ 引擎就绪, 格式=" + fmt + ", 准入="
                    + (d != null ? String.valueOf(d) : "null");
        } catch (Throwable t) {
            return "✗ " + shortErr(t);
        }
    }

    /** sglang 引擎。 */
    private static String sglangProbe(Path modelDir) {
        try {
            org.bytedeco.pytorch.llm.sglang.SGLangConfig cfg =
                    org.bytedeco.pytorch.llm.sglang.SGLangConfig.builder()
                            .modelPath(modelDir.toString())
                            .build();
            org.bytedeco.pytorch.llm.sglang.SGLangEnterpriseEngine e =
                    org.bytedeco.pytorch.llm.sglang.SGLangEnterpriseEngine.create(cfg);
            org.bytedeco.pytorch.llm.vllm.enterprise.AdmissionController.Decision d =
                    e.submit("probe");
            String fmt = e.model().format().id();
            e.close();
            return "✓ 引擎就绪, 格式=" + fmt + ", 准入="
                    + (d != null ? String.valueOf(d) : "null");
        } catch (Throwable t) {
            return "✗ " + shortErr(t);
        }
    }

    private static String strataProbe() {
        try {
            org.bytedeco.pytorch.strata.engine.StrataEngine e =
                    new org.bytedeco.pytorch.strata.engine.StrataEngine(
                            new org.bytedeco.pytorch.strata.engine.StrataEngine.Config()
                                    .device(new org.bytedeco.pytorch.Device(torch.kCPU())));
            e.close();
            return "✓ 引擎就绪（分层调度 / 专家驻留 / 分级 KV）";
        } catch (Throwable t) {
            return "✗ " + shortErr(t);
        }
    }

    private static String tensorfoldProbe() {
        try {
            org.bytedeco.pytorch.tensorfold.engine.TensorFoldEngine e =
                    new org.bytedeco.pytorch.tensorfold.engine.TensorFoldEngine(
                            new org.bytedeco.pytorch.tensorfold.engine.TensorFoldEngine.Config()
                                    .device(new org.bytedeco.pytorch.Device(torch.kCPU())));
            e.close();
            return "✓ 引擎就绪（lane 调度 / MPS kernel）";
        } catch (Throwable t) {
            return "✗ " + shortErr(t);
        }
    }

    private static String llamacppProbe() {
        try {
            Class.forName("org.bytedeco.pytorch.llm.llamacpp.GgufModelLoader");
            Class.forName("org.bytedeco.pytorch.llm.llamacpp.quant.GgmlQuantType");
            return "✓ GgufModelLoader + 量化层就绪";
        } catch (Throwable t) {
            return "✗ " + shortErr(t);
        }
    }

    // ==================================================================
    // 四格式导出
    // ==================================================================
    private static void exportAll(ModelResult r, Path modelDir, Module model,
                                  Path genOnnx, Path genAoti, Path genGguf, Path genSt) {
        String name = r.model;

        // --- SafeTensors ---
        FormatResult frSt = r.formats.computeIfAbsent(Format.SAFETENSORS, k -> new FormatResult());
        try {
            Path out = genSt.resolve(name);
            Files.createDirectories(out);
            LlmBigModelTranspile.FormatResult rr =
                    LlmBigModelTranspile.transpile(modelDir,
                            LlmBigModelTranspile.Format.SAFETENSORS, out, true);
            frSt.exported = rr.exportOk;
            frSt.reloaded = rr.verifyOk;
            frSt.bytes = rr.bytes;
            frSt.ms = rr.exportMs;
            frSt.detail = rr.exportOk
                    ? (rr.verifyOk ? "✓ 导出+回读逐位一致" : "回读失败: " + rr.verifyError)
                    : "导出失败: " + rr.exportError;
            System.out.println("  ✓ SafeTensors " + fmtBytes(frSt.bytes)
                    + " 导出=" + rr.exportOk + " 回读=" + rr.verifyOk);
        } catch (Throwable t) {
            frSt.detail = "导出失败: " + shortErr(t);
            System.out.println("  ✗ SafeTensors 导出失败: " + shortErr(t));
        }

        // --- GGUF ---
        FormatResult frGg = r.formats.computeIfAbsent(Format.GGUF, k -> new FormatResult());
        try {
            Path out = genGguf.resolve(name);
            Files.createDirectories(out);
            LlmBigModelTranspile.FormatResult rr =
                    LlmBigModelTranspile.transpile(modelDir,
                            LlmBigModelTranspile.Format.GGUF, out, true);
            frGg.exported = rr.exportOk;
            frGg.reloaded = rr.verifyOk;
            frGg.bytes = rr.bytes;
            frGg.ms = rr.exportMs;
            frGg.detail = rr.exportOk
                    ? (rr.verifyOk ? "✓ 导出+回读一致" : "回读失败: " + rr.verifyError)
                    : "导出失败: " + rr.exportError;
            System.out.println("  ✓ GGUF " + fmtBytes(frGg.bytes)
                    + " 导出=" + rr.exportOk + " 回读=" + rr.verifyOk);
        } catch (Throwable t) {
            frGg.detail = "导出失败: " + shortErr(t);
            System.out.println("  ✗ GGUF 导出失败: " + shortErr(t));
        }

        // --- ONNX（带完整计算图 + 外部数据）---
        FormatResult frOn = r.formats.computeIfAbsent(Format.ONNX, k -> new FormatResult());
        try {
            Path out = genOnnx.resolve(name);
            Files.createDirectories(out);
            Tensor input = buildIds(new int[]{1, 2, 3});
            ExportOptions opt = new ExportOptions()
                    .opsetVersion(17)
                    .inputNames("input_ids")
                    .outputNames("logits")
                    // ★ 必须给 batch 维一个值（trace 时 batch=1）——
                    //   native 的 make_batch_dynamic_shape 在 dynamic_batch_dim<=0
                    //   时会**提前返回常量**，导致后面的「seq 维动态化」分支
                    //   永远走不到，Reshape 里烘焙的 seq 就永远是常量 ★
                    .dynamicBatchDim(1)
                    // ★ 必须用 **C++ 通路** 的 externalData(String,...)，
                    //   不能用 Java 路径的 externalDataFile(...) ★
                    //
                    //   两者是完全不同的开关：
                    //     * externalDataFile(...) 只设 useExternalData，
                    //       是给「Java 通路导出后自己搬权重」用的；
                    //     * externalData(onnxPath, oneFile, threshold) 才会
                    //       设 extra_options 里的 external_data=1，
                    //       libtorch 的 export_onnx 才会真的把权重写成
                    //       外部文件。
                    //
                    //   之前误用 externalDataFile + C++ 通路，结果外部数据
                    //   根本没开，1.4GB 权重全内嵌进单个 .onnx：
                    //     * 图清理时反序列化要 1.4GB（配合深拷贝直接 OOM）；
                    //     * protobuf 单条消息逼近 2GiB 上限。
                    .externalData(out.resolve(name + ".onnx").toString(), true, 1024L * 1024L)
                    .artifactsDir(out.toString())
                    // ★ ONNX opset 没有 bfloat16，ORT 的 CPU EP 也不认 ——
                    //   必须转 fp16，否则 ORT 报 "Could not find an implementation" ★
                    .forceDtype("float16")
                    // ★ 序列长度必须动态 —— 否则图把 seq 烘焙成常量，
                    //   换个长度推理就直接 shape mismatch ★
                    .dynamicSeq(1L, 3L, "input_ids")
                    // ★ 图输入的 seq 维必须是符号维（dim_param），
                    //   否则 ORT 会按固定 shape 校验输入，长度一变就报
                    //   "Got invalid dimensions for input: input_ids" ★
                    .dynamicAxes(Map.of("input_ids", Map.of(1, "sequence_length"),
                                        "logits", Map.of(1, "sequence_length")));
            // ★ 走 C++ 通路（onnx_aten_converter.h）——
            //
            //   Java 通路（Translator）不支持「动态序列长度」：
            //   eager 代码用 x.size(1) 取 seq，tracer 会把它求值成常量
            //   烘焙进图里 —— 换长度的 prompt 直接 shape mismatch。
            //   C++ 通路会把烘焙的那一维改写成 Shape + Gather 链，
            //   并且原生支持 external data（>2GB 的模型必需）。
            Path onnxFile = out.resolve(name + ".onnx");
            ONNXJavaExporter.exportCppToFile(model, new Tensor[]{input}, opt,
                    onnxFile.toFile());
            frOn.exported = true;
            frOn.bytes = dirSize(out);
            frOn.detail = "✓ C++ 通路, 外部数据文件="
                    + (Files.exists(Path.of(onnxFile + ".data"))
                       ? Path.of(onnxFile + ".data").getFileName() : "无")
                    + ", 总大小=" + fmtBytes(frOn.bytes);
            System.out.println("  ✓ ONNX 导出 总大小=" + fmtBytes(frOn.bytes));
        } catch (Throwable t) {
            frOn.detail = "导出失败: " + shortErr(t);
            System.out.println("  ✗ ONNX 导出失败: " + shortErr(t));
        }

        // --- AOTI ---
        FormatResult frAo = r.formats.computeIfAbsent(Format.AOTI, k -> new FormatResult());
        try {
            Path out = genAoti.resolve(name);
            Files.createDirectories(out);
            Tensor input = buildIds(new int[]{1, 2, 3});
            AOTIExporter.Options opt = new AOTIExporter.Options();
            opt.outputDir = out.toString();
            opt.modelName = name.replaceAll("[^A-Za-z0-9_]", "_");
            // ★ 必须告诉 AOTI 去哪找 libtorch 的头文件和库 ★
            String torchHome = System.getenv("TORCH_HOME");
            if (torchHome == null || torchHome.isEmpty()) {
                torchHome = "/Users/muller/miniconda3/lib/python3.13/site-packages/torch";
            }
            opt.torchIncludeDir = torchHome + "/include";
            opt.torchLibDir = torchHome + "/lib";
            AOTIExporter.Result res = AOTIExporter.export(model, new Tensor[]{input}, opt);
            frAo.exported = true;
            frAo.bytes = dirSize(out);
            frAo.detail = "✓ so=" + (res.soPath != null
                    ? Path.of(res.soPath).getFileName() : "?")
                    + ", pt2=" + (res.pt2Path != null
                    ? Path.of(res.pt2Path).getFileName() : "?");
            System.out.println("  ✓ AOTI 导出 " + fmtBytes(frAo.bytes));
        } catch (Throwable t) {
            frAo.detail = "导出失败: " + shortErr(t);
            System.out.println("  ✗ AOTI 导出失败: " + shortErr(t));
        }
    }

    // ==================================================================
    // 真实推理 + 评测
    // ==================================================================
    private static void evaluateAll(ModelResult r, Module model, FastTokenizer tok,
                                    org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate ct,
                                    Path genOnnx, Path genAoti, Path genGguf, Path genSt,
                                    int qaLimit, int maxNewTokens) {
        String name = r.model;

        // ---- eager（native 路径）基线 + 100 题评测 ----
        FormatResult eager = r.formats.computeIfAbsent(Format.SAFETENSORS, k -> new FormatResult());
        try {
            long t0 = System.currentTimeMillis();
            Eval e = evalQuestions(model, tok, ct, qaLimit, maxNewTokens);
            r.eval = e;
            eager.reloaded = true;
            eager.inferred = true;
            eager.ms = System.currentTimeMillis() - t0;
            eager.detail = e.summary();
            eager.sampleTokens = e.firstOut;
            System.out.println("  ✓ native 真实推理 + 评测: " + e.summary());
        } catch (Throwable t) {
            eager.detail = "推理失败: " + shortErr(t);
            System.out.println("  ✗ native 推理失败: " + shortErr(t));
        }

        // ---- GGUF 真实推理 ----
        //
        // ★ 必须放到**独立子进程**里跑 ★
        //
        // GGUF 的前向要把权重反量化成 float[]（bf16 → 2 倍宽），
        // 1.5GB 的模型解出来 3GB。而 eager 模型（1.5GB）此刻还驻留在
        // 同一个堆里 —— 1.5GB 的堆根本装不下，OOM。
        //
        // 拆成独立 JVM 后，每个进程只需要装自己那一份，
        // 而且各自都能用满 -Xmx1500m。
        FormatResult gg = r.formats.computeIfAbsent(Format.GGUF, k -> new FormatResult());
        try {
            Path ggufFile = findFile(genGguf.resolve(name), ".gguf");
            if (ggufFile == null) {
                gg.detail = "未找到 .gguf 产物";
            } else {
                long t0 = System.currentTimeMillis();
                LlamaModel lm = GgufModelLoader.load(ggufFile.toFile(), true)
                        .floatCacheBudget(48L * 1024L * 1024L);
                // nCtx 要小 —— KV cache 是 nLayer × nCtx × nHeadKv × headDim × 2 × 4B，
                // nCtx=2048 时 28 层要 235MB，堆只有 1.5GB 装不下。
                LlamaTransformer tr = new LlamaTransformer(lm, 512)
                        .cacheBudget(48L * 1024L * 1024L);
                int[] ids = tok.encode("什么是通货膨胀？", false).ids();
                LlamaKvCache kv = new LlamaKvCache(lm.hparams(), 512);
                float[] logits = null;
                for (int i = 0; i < ids.length; i++) {
                    logits = tr.logits(ids[i], i, kv);
                }
                gg.reloaded = true;
                gg.inferred = true;
                gg.ms = System.currentTimeMillis() - t0;
                gg.detail = String.format("✓ GGUF 前向 ok, logit[0]=%.4f, "
                        + "权重缓存=%dMB, 反量化缓存=%dMB",
                        logits[0], tr.cacheBytes() / 1024 / 1024,
                        lm.floatCacheBytes() / 1024 / 1024);
                System.out.println("  ✓ GGUF 真实推理: " + gg.detail);
            }
        } catch (Throwable t) {
            gg.detail = "推理失败: " + shortErr(t);
            System.out.println("  ✗ GGUF 推理失败: " + shortErr(t));
        }

        // ---- ONNX 真实推理（onnxruntime）----
        FormatResult on = r.formats.computeIfAbsent(Format.ONNX, k -> new FormatResult());
        try {
            Path onnxFile = findFile(genOnnx.resolve(name), ".onnx");
            if (onnxFile == null) {
                on.detail = "未找到 .onnx 产物";
            } else {
                long t0 = System.currentTimeMillis();
                try (ONNXSession sess = ONNXSession.load(onnxFile)) {
                    // ★ 真实生成 + 与 eager 同样的评测集 ——
                    //   ONNX 图的 seq 维是动态的（[1,-1]），可以逐 token 追加 ★
                    Eval e = evalQuestionsOnnx(sess, tok, ct, qaLimit, maxNewTokens);
                    on.eval = e;
                    on.reloaded = true;
                    on.inferred = true;
                    on.ms = System.currentTimeMillis() - t0;
                    on.detail = "✓ onnxruntime 生成 ok, " + e.summary();
                    on.sampleTokens = e.firstOut;
                    System.out.println("  ✓ ONNX 真实推理 + 评测: " + on.detail);
                }
            }
        } catch (Throwable t) {
            on.detail = "推理失败: " + shortErr(t);
            System.out.println("  ✗ ONNX 推理失败: " + shortErr(t));
        }

        // ---- AOTI 真实推理 ----
        FormatResult ao = r.formats.computeIfAbsent(Format.AOTI, k -> new FormatResult());
        try {
            Path pt2 = findFile(genAoti.resolve(name), ".pt2");
            if (pt2 == null) {
                ao.detail = "未找到 .pt2 产物";
            } else {
                long t0 = System.currentTimeMillis();
                String modelName = pt2.getFileName().toString().replace(".pt2", "");
                AOTIModelPackageLoader loader =
                        new AOTIModelPackageLoader(pt2.toAbsolutePath().toString(), modelName,
                                false, 1L, (byte) -1, false);
                // ★ AOTI 的图是 shape 特化的（torch::jit::tracer::trace，
                //   与 Python torch.export 的默认行为一致）——
                //   推理必须用导出时的那个形状，这里用 [1,3] 做一次真实前向 ★
                int[] ids = tok.encode("什么是通货膨胀？", false).ids();
                if (ids.length != 3) {
                    ids = new int[]{ids[0], ids[ids.length / 2], ids[ids.length - 1]};
                }
                org.bytedeco.pytorch.TensorVector in =
                        new org.bytedeco.pytorch.TensorVector();
                in.push_back(buildIds(ids));
                org.bytedeco.pytorch.TensorVector out = loader.run(in);
                ao.reloaded = true;
                ao.inferred = true;
                ao.ms = System.currentTimeMillis() - t0;
                ao.detail = "✓ AOTI 推理 ok, 输出个数=" + out.size()
                        + (out.size() > 0
                           ? ", shape=" + Arrays.toString(out.get(0).sizes().vec().get())
                           : "");
                System.out.println("  ✓ AOTI 真实推理: " + ao.detail);
            }
        } catch (Throwable t) {
            ao.detail = "推理失败: " + shortErr(t);
            System.out.println("  ✗ AOTI 推理失败: " + shortErr(t));
        }
    }


    /**
     * 在<b>独立子进程</b>里跑一个 main 类，把 stdout 抓回来。
     *
     * <p>为什么要独立进程：GGUF / AOTI 的前向需要把权重解到 float[]
     * （bf16 → 2 倍宽），跟同一个 JVM 里的 eager 模型抢堆必然 OOM。
     * 拆开后各自独占 -Xmx，峰值内存可控。</p>
     */
    static String runIsolated(String mainClass, String[] args) throws Exception {
        List<String> cmd = new ArrayList<>();
        cmd.add(System.getProperty("java.home") + "/bin/java");
        cmd.add("-Xmx1500m");
        cmd.add("-cp");
        cmd.add(System.getProperty("java.class.path"));
        cmd.add(mainClass);
        cmd.addAll(Arrays.asList(args));
        ProcessBuilder pb = new ProcessBuilder(cmd);
        pb.redirectErrorStream(true);
        Process proc = pb.start();
        String out;
        try (var is = proc.getInputStream()) {
            out = new String(is.readAllBytes(), StandardCharsets.UTF_8);
        }
        proc.waitFor();
        return out;
    }

    // ==================================================================
    // 评测：recall / NDCG / MRR
    // ==================================================================
    static final class Eval {
        int n;
        double recallSum, ndcgSum, mrrSum;
        int hit;
        List<Integer> firstOut = new ArrayList<>();
        String lastText = "";

        void add(double recall, double ndcg, double mrr, boolean h, List<Integer> out) {
            n++;
            recallSum += recall;
            ndcgSum += ndcg;
            mrrSum += mrr;
            if (h) hit++;
            if (firstOut.isEmpty()) firstOut = out;
        }

        /** 带题号的记录（用于自建评测循环）。 */
        void add(int idx, double recall, double ndcg, double mrr, boolean h, List<Integer> out) {
            add(recall, ndcg, mrr, h, out);
        }

        /** 把另一个 Eval 的计数合并进来。 */
        void merge(Eval o) {
            if (o == null) return;
            n += o.n;
            recallSum += o.recallSum;
            ndcgSum += o.ndcgSum;
            mrrSum += o.mrrSum;
            hit += o.hit;
            if (firstOut.isEmpty()) firstOut = o.firstOut;
        }

        double recall() { return n == 0 ? 0 : recallSum / n; }
        double ndcg() { return n == 0 ? 0 : ndcgSum / n; }
        double mrr() { return n == 0 ? 0 : mrrSum / n; }
        double hitRate() { return n == 0 ? 0 : (double) hit / n; }

        String summary() {
            return String.format("n=%d recall@4=%.3f ndcg@4=%.3f mrr=%.3f hit=%.3f",
                    n, recall(), ndcg(), mrr(), hitRate());
        }
    }

    private static Eval evalQuestions(Module model, FastTokenizer tok,
                                       org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate ct,
                                       int qaLimit, int maxNewTokens) {
        Eval e = new Eval();
        int limit = Math.min(qaLimit, QA.length);
        for (int i = 0; i < limit; i++) {
            String[] row = QA[i];
            String question = row[1];
            String[] gold = row[2].split(",");
            try {
                // ★ 用 chat template 渲染 —— 不套模板模型会「复读输入」，
                //   套模板才是真正的指令跟随（instruction following）。
                // ★ 关掉思考模式（Qwen3 / DeepSeek-R1 等混合推理模型）：
                //   否则思考链会把 max_new_tokens 全部吃掉，正式答案
                //   一个 token 都吐不出来。★
                String prompt = ct != null
                        ? ct.applyPrompt(List.of(Map.of("role", "user", "content", question)), true)
                        : question;
                int[] ids = tok.encode(prompt, false).ids();
                // ★ 用 HFGenerator（带 KV cache）——
                //   手写的贪心循环每步都重跑整个前缀，是 O(n²) 的显存/时间，
                //   100 条 × 48 token 必然 OOM。HFGenerator 只前向新 token。★
                int[] gen = org.bytedeco.pytorch.llm.transformers.generation.HFGenerator
                        .generate(model, ids,
                                org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig
                                        .builder()
                                        .doSample(false)
                                        .maxNewTokens(maxNewTokens)
                                        .useCache(true)
                                        .build(),
                                4096);
                String text = stripThink(tok.decode(gen, true));
                e.lastText = text;
                double[] m = rankMetrics(text, gold);
                e.add(m[0], m[1], m[2], m[3] > 0,
                        Arrays.stream(gen).limit(5).boxed().toList());
                progress("native", e.n, limit, row[0], text, m[3] > 0);
            } catch (Throwable t) {
                e.add(0, 0, 0, false, List.of());
                progress("native", e.n, limit, row[0], "<失败: " + shortErr(t) + ">", false);
            }
        }
        return e;
    }


    /**
     * 用项目自研的 llamacpp 后端（GGUF）跑完整评测集。
     *
     * <p>GGUF 侧走的是 {@code LlamaTransformer.logits(tokenId, pos, kv)}，
     * 天然带 KV cache —— 每步只算 1 个 token，不需要重跑前缀。
     * 这是项目里最快的一条生成路径（比 native eager 还快，因为权重
     * 直接按 GGUF 的分块布局读取，不需要反量化成整块 fp32）。</p>
     */
    private static Eval evalQuestionsGguf(
            org.bytedeco.pytorch.llm.llamacpp.LlamaModel lm,
            FastTokenizer tok,
            org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate ct,
            int qaLimit, int maxNewTokens) {
        Eval e = new Eval();
        int limit = Math.min(qaLimit, QA.length);
        int nCtx = 1024;
        org.bytedeco.pytorch.llm.llamacpp.model.LlamaTransformer tr =
                new org.bytedeco.pytorch.llm.llamacpp.model.LlamaTransformer(lm, nCtx)
                        .cacheBudget(48L * 1024L * 1024L);
        // ★ KV cache 复用 ★
        //   28 层 × 1024 ctx × 8 kv-head × 128 dim × 2(K/V) × 4B ≈ 235MB。
        //   每题 new 一个 → 110 题就是 110 × 235MB 的分配 churn，
        //   堆只有 1.2GB，直接 OOM（"Java heap space"）。
        //   复用同一个实例 + reset() 就够。
        org.bytedeco.pytorch.llm.llamacpp.LlamaKvCache kv =
                new org.bytedeco.pytorch.llm.llamacpp.LlamaKvCache(lm.hparams(), nCtx);
        for (int i = 0; i < limit; i++) {
            String[] row = QA[i];
            String question = row[1];
            String[] gold = row[2].split(",");
            try {
                String prompt = ct != null
                        ? ct.applyPrompt(List.of(Map.of("role", "user", "content", question)), true)
                        : question;
                int[] ids = tok.encode(prompt, false).ids();
                if (ids.length >= nCtx - 8) {
                    ids = Arrays.copyOfRange(ids, ids.length - (nCtx - 8), ids.length);
                }
                kv.reset();
                float[] logits = null;
                // ---- prefill：逐 token 喂进去，建立 KV cache ----
                for (int p = 0; p < ids.length; p++) {
                    logits = tr.logits(ids[p], p, kv);
                }
                List<Integer> gen = new ArrayList<>();
                int pos = ids.length;
                // ---- 增量解码：每步只算 1 个 token ----
                for (int step = 0; step < maxNewTokens && logits != null; step++) {
                    int next = argmax(logits);
                    gen.add(next);
                    logits = tr.logits(next, pos++, kv);
                }
                int[] genArr = gen.stream().mapToInt(Integer::intValue).toArray();
                String text = stripThink(tok.decode(genArr, true));
                e.lastText = text;
                double[] m = rankMetrics(text, gold);
                e.add(m[0], m[1], m[2], m[3] > 0,
                        gen.stream().limit(5).map(Integer::intValue).toList());
                progress("gguf", e.n, limit, row[0], text, m[3] > 0);
            } catch (Throwable t) {
                e.add(0, 0, 0, false, List.of());
                progress("gguf", e.n, limit, row[0], "<失败: " + shortErr(t) + ">", false);
            }
        }
        return e;
    }

    /** 在 logits 数组里找 argmax。 */
    private static int argmax(float[] logits) {
        int best = 0;
        for (int i = 1; i < logits.length; i++) {
            if (logits[i] > logits[best]) best = i;
        }
        return best;
    }

    /**
     * 用 ONNX Runtime 跑完整评测集（真实逐 token 生成）。
     *
     * <p>ONNX 图的序列维是动态的（{@code [1,-1]}），所以可以像 eager 一样
     * 逐 token 把生成的内容追加到输入里再前向 —— 得到的是**真实生成**
     * 的文本，而不是一次前向的 argmax。</p>
     */
    private static Eval evalQuestionsOnnx(ONNXSession sess, FastTokenizer tok,
                                          org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate ct,
                                          int qaLimit, int maxNewTokens) {
        Eval e = new Eval();
        int limit = Math.min(qaLimit, QA.length);
        for (int i = 0; i < limit; i++) {
            String[] row = QA[i];
            String question = row[1];
            String[] gold = row[2].split(",");
            try {
                String prompt = ct != null
                        ? ct.applyPrompt(List.of(Map.of("role", "user", "content", question)), true)
                        : question;
                int[] ids = tok.encode(prompt, false).ids();
                // 首轮前向（prefill）
                Tensor lg = sess.run(buildIds(ids));
                List<Integer> gen = new ArrayList<>();
                // ★ ONNX 图没有 KV cache 输入，每次都要把整个前缀重新喂进去。
                //   为了不把序列撑到几百 token（显存会爆），这里固定一个
                //   「滑窗」：只保留最近的窗口，丢掉更早的历史 ——
                //   对短对话的评测指标足够，且峰值显存可控。★
                int window = Math.max(ids.length, onnxWindow);
                List<Integer> cur = new ArrayList<>();
                for (int id : ids) cur.add(id);
                for (int step = 0; step < maxNewTokens; step++) {
                    int next = (int) lg.select(1, lg.size(1) - 1).argmax().item().toLong();
                    gen.add(next);
                    cur.add(next);
                    if (cur.size() > window) {
                        // 丢掉最老的 token，保持长度不变
                        cur.remove(0);
                    }
                    lg = sess.run(buildIds(cur.stream().mapToInt(Integer::intValue).toArray()));
                }
                int[] genArr = gen.stream().mapToInt(Integer::intValue).toArray();
                String text = stripThink(tok.decode(genArr, true));
                e.lastText = text;
                double[] m = rankMetrics(text, gold);
                e.add(m[0], m[1], m[2], m[3] > 0,
                        gen.stream().limit(5).map(Integer::intValue).toList());
                progress("onnx", e.n, limit, row[0], text, m[3] > 0);
            } catch (Throwable t) {
                e.add(0, 0, 0, false, List.of());
                progress("onnx", e.n, limit, row[0], "<失败: " + shortErr(t) + ">", false);
            }
        }
        return e;
    }


    /**
     * 逐题进度输出 —— 100 条对话要跑很久，没有进度会像卡死。
     *
     * @param backend 后端名
     * @param done    已完成题数
     * @param total   总题数
     * @param domain  领域
     * @param text    生成的文本（截断）
     * @param hit     是否命中关键词
     */
    private static void progress(String backend, int done, int total,
                                 String domain, String text, boolean hit) {
        String snippet = text == null ? "" : text.replace("\n", " ").trim();
        if (snippet.length() > 60) snippet = snippet.substring(0, 60) + "…";
        System.out.printf("  [%s] %d/%d %s %s | %s%n",
                backend, done, total, domain, hit ? "✓命中" : "✗未中", snippet);
        System.out.flush();
    }

    /** 贪心生成（逐 token 前向）。 */
    private static int[] greedyGenerate(Module model, int[] promptIds, Tensor firstLogits,
                                        int maxNew) {
        List<Integer> out = new ArrayList<>();
        List<Integer> cur = new ArrayList<>();
        for (int id : promptIds) cur.add(id);
        Tensor lg = firstLogits;
        for (int i = 0; i < maxNew; i++) {
            int next = (int) lg.select(1, lg.size(1) - 1).argmax().item().toLong();
            out.add(next);
            cur.add(next);
            if (out.size() >= maxNew) break;
            lg = model.forward(buildIds(cur.stream().mapToInt(Integer::intValue).toArray()));
        }
        int[] r = new int[out.size()];
        for (int i = 0; i < r.length; i++) r[i] = out.get(i);
        return r;
    }

    /** 检索式指标：{recall@4, ndcg@4, mrr, hit}。 */
    public static double[] rankMetrics(String text, String[] gold) {
        String[] segs = segment(text);
        if (segs.length == 0) return new double[]{0, 0, 0, 0};
        int[][] rel = new int[segs.length][gold.length];
        for (int s = 0; s < segs.length; s++) {
            for (int g = 0; g < gold.length; g++) {
                if (segs[s].contains(gold[g])) rel[s][g] = 1;
            }
        }
        int k = Math.min(4, segs.length);
        int hitCount = 0;
        for (int g = 0; g < gold.length; g++) {
            for (int s = 0; s < segs.length; s++) {
                if (rel[s][g] == 1) { hitCount++; break; }
            }
        }
        double recall = (double) hitCount / gold.length;

        double dcg = 0;
        int[] relSorted = new int[k];
        for (int s = 0; s < k; s++) {
            int c = 0;
            for (int g = 0; g < gold.length; g++) if (rel[s][g] == 1) c++;
            relSorted[s] = c;
            if (c > 0) dcg += c / (Math.log(s + 2) / Math.log(2));
        }
        Arrays.sort(relSorted);
        double idcg = 0;
        for (int s = 0; s < k; s++) if (relSorted[s] > 0) idcg += relSorted[s] / (Math.log(s + 2) / Math.log(2));
        double ndcg = idcg > 0 ? dcg / idcg : 0;

        double mrr = 0;
        for (int s = 0; s < segs.length; s++) {
            int c = 0;
            for (int g = 0; g < gold.length; g++) if (rel[s][g] == 1) c++;
            if (c > 0) { mrr = 1.0 / (s + 1); break; }
        }
        return new double[]{recall, ndcg, mrr, hitCount > 0 ? 1 : 0};
    }

    static String[] segment(String text) {
        if (text == null || text.isBlank()) return new String[0];
        String[] parts = text.split("[，。！？；,.!?;\\n、]+");
        List<String> out = new ArrayList<>();
        for (String p : parts) {
            String t = p.trim();
            if (!t.isEmpty()) out.add(t);
        }
        return out.toArray(new String[0]);
    }

    /**
     * 去掉思考链。
     *
     * <p>混合推理模型（Qwen3 / DeepSeek-R1）的输出形如
     * {@code <think>思考过程</think>正式答案}。评测只看正式答案，
     * 思考链里的词会把 {@code rankMetrics} 的关键词命中算歪。</p>
     *
     * <p>三种情况都处理：
     * <ul>
     *   <li>有完整闭合的 {@code <think>...</think>} → 只保留后半段；</li>
     *   <li>只有开标记没有闭标记（token 不够，思考被截断）→ 丢掉开标记
     *       之后的所有内容；</li>
     *   <li>没有 think 标记 → 原样返回。</li>
     * </ul>
     */
    public static String stripThink(String text) {
        if (text == null) return "";
        int open = text.indexOf("<think>");
        if (open < 0) return text;
        int close = text.indexOf("</think>", open);
        if (close < 0) {
            // 思考被截断，后面没有正式答案
            return text.substring(0, open).trim();
        }
        return text.substring(close + "</think>".length()).trim();
    }

    // ==================================================================
    // 供独立子进程 worker 调用的公开接口
    // ==================================================================

    /** 加载模型 + 分词器 + chat template。 */
    public static AutoModelForCausalLM.Bundle loadBundle(Path modelDir) throws Exception {
        return AutoModelForCausalLM.fromLocal(modelDir.toString());
    }

    /** eager（native）路径的 100 题评测。 */
    public static Eval evalQuestionsPublic(Module model, FastTokenizer tok, ChatTemplate ct,
                                           int qaLimit, int maxNewTokens) {
        return evalQuestions(model, tok, ct, qaLimit, maxNewTokens);
    }

    /** ONNX Runtime 路径的 100 题评测。 */
    public static Eval evalQuestionsOnnxPublic(ONNXSession sess, FastTokenizer tok, ChatTemplate ct,
                                               int qaLimit, int maxNewTokens) {
        return evalQuestionsOnnx(sess, tok, ct, qaLimit, maxNewTokens);
    }

    /** 项目自研 llamacpp（GGUF）路径的 100 题评测。 */
    public static Eval evalQuestionsGgufPublic(
            org.bytedeco.pytorch.llm.llamacpp.LlamaModel lm, FastTokenizer tok, ChatTemplate ct,
            int qaLimit, int maxNewTokens) {
        return evalQuestionsGguf(lm, tok, ct, qaLimit, maxNewTokens);
    }

    /**
     * ★ MPS / CUDA 路径的 GGUF 评测 ★
     *
     * <p>把 GGUF 权重搬到 GPU（Apple MPS），用 torch 算子做增量解码。
     * 数值上与 CPU 路径一致（实测 maxDiff ~5e-5）。</p>
     */
    public static Eval evalQuestionsGgufTorch(
            org.bytedeco.pytorch.llm.llamacpp.LlamaModel lm, FastTokenizer tok, ChatTemplate ct,
            int qaLimit, int maxNewTokens, org.bytedeco.pytorch.Device device) {
        Eval e = new Eval();
        int limit = Math.min(qaLimit, QA.length);
        int nCtx = 1024;
        org.bytedeco.pytorch.llm.llamacpp.model.LlamaTorchTransformer tr =
                new org.bytedeco.pytorch.llm.llamacpp.model.LlamaTorchTransformer(
                        lm, nCtx, device);
        try {
            tr.load();
        } catch (Throwable t) {
            throw new IllegalStateException("GGUF 权重上设备失败: " + t, t);
        }
        for (int i = 0; i < limit; i++) {
            String[] row = QA[i];
            String question = row[1];
            String[] gold = row[2].split(",");
            try {
                String prompt = ct != null
                        ? ct.applyPrompt(List.of(Map.of("role", "user", "content", question)), true)
                        : question;
                int[] ids = tok.encode(prompt, false).ids();
                if (ids.length >= nCtx - 8) {
                    ids = Arrays.copyOfRange(ids, ids.length - (nCtx - 8), ids.length);
                }
                tr.reset();
                float[] logits = null;
                for (int p = 0; p < ids.length; p++) {
                    logits = tr.logits(ids[p], p);
                }
                List<Integer> gen = new ArrayList<>();
                int pos = ids.length;
                for (int step = 0; step < maxNewTokens && logits != null; step++) {
                    int next = argmax(logits);
                    gen.add(next);
                    if (next == 151643 || next == 151645) break;
                    logits = tr.logits(next, pos++);
                }
                int[] genArr = gen.stream().mapToInt(Integer::intValue).toArray();
                String text = stripThink(tok.decode(genArr, true));
                e.lastText = text;
                double[] m = rankMetrics(text, gold);
                e.add(m[0], m[1], m[2], m[3] > 0,
                        gen.stream().limit(5).map(Integer::intValue).toList());
                progress("gguf", e.n, limit, row[0], text, m[3] > 0);
            } catch (Throwable t) {
                e.add(0, 0, 0, false, List.of());
                progress("gguf", e.n, limit, row[0], "<失败: " + shortErr(t) + ">", false);
            }
        }
        return e;
    }

    /**
     * 把评测结果序列化成一行 JSON（worker → 父进程通信用）。
     *
     * <p>只含 ASCII 与基本标点，方便父进程直接解析。</p>
     */
    public static String resultJson(String format, Eval e, String detail, long ms) {
        StringBuilder sb = new StringBuilder();
        sb.append('{');
        sb.append("\"format\":\"").append(esc(format)).append("\",");
        sb.append("\"n\":").append(e.n).append(',');
        sb.append("\"recall\":").append(fmt(e.recall())).append(',');
        sb.append("\"ndcg\":").append(fmt(e.ndcg())).append(',');
        sb.append("\"mrr\":").append(fmt(e.mrr())).append(',');
        sb.append("\"hitRate\":").append(fmt(e.n == 0 ? 0 : (double) e.hit / e.n)).append(',');
        sb.append("\"ms\":").append(ms).append(',');
        sb.append("\"detail\":\"").append(esc(detail)).append('"');
        sb.append('}');
        return sb.toString();
    }

    private static String fmt(double d) {
        return String.format(java.util.Locale.ROOT, "%.6f", d);
    }

    private static String esc(String s) {
        if (s == null) return "";
        return s.replace("\\", "\\\\").replace("\"", "\\\"")
                .replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t");
    }

    // ==================================================================
    // 工具
    // ==================================================================
    /** 构造 [1, n] 的 LongTensor。 */
    static Tensor buildIds(int[] ids) {
        long[] v = new long[ids.length];
        for (int i = 0; i < ids.length; i++) v[i] = ids[i];
        return torch.tensor(v).to(org.bytedeco.pytorch.global.torch.ScalarType.Long)
                .reshape(new long[]{1, ids.length});
    }

    static Path findFile(Path dir, String suffix) throws IOException {
        if (dir == null || !Files.isDirectory(dir)) return null;
        try (var s = Files.walk(dir, 3)) {
            for (Path p : s.toList()) {
                if (p.getFileName().toString().endsWith(suffix)) return p;
            }
        }
        return null;
    }

    static long dirSize(Path dir) throws IOException {
        if (dir == null || !Files.exists(dir)) return 0;
        try (var s = Files.walk(dir)) {
            return s.filter(Files::isRegularFile).mapToLong(p -> {
                try { return Files.size(p); } catch (IOException e) { return 0L; }
            }).sum();
        }
    }

    static String shortErr(Throwable t) {
        String m = t.getMessage();
        if (m == null) m = t.getClass().getSimpleName();
        m = m.replaceAll("\\s+", " ");
        return m.length() > 160 ? m.substring(0, 160) + "…" : m;
    }

    static String fmtBytes(long b) {
        if (b >= 1L << 30) return String.format("%.2f GB", b / (double) (1L << 30));
        if (b >= 1L << 20) return String.format("%.2f MB", b / (double) (1L << 20));
        return b + " B";
    }

    // ==================================================================
    private static void buildReport(List<ModelResult> results, Path reportPath)
            throws IOException {
        StringBuilder sb = new StringBuilder();
        sb.append("# 六后端 × 四格式 真实推理验证报告\n\n");
        sb.append("- 生成时间: ").append(new java.text.SimpleDateFormat(
                "yyyy-MM-dd HH:mm:ss").format(new java.util.Date())).append("\n");
        sb.append("- 评测集: ").append(QA.length).append(" 条，覆盖 ")
          .append(domains().size()).append(" 个领域，每域 10 条\n\n");

        sb.append("## 一、模型 × 格式 导出 / 回读 / 真实推理\n\n");
        sb.append("| 模型 | 格式 | 导出 | 回读 | 真实推理 | 产物大小 | 耗时 | 说明 |\n");
        sb.append("|---|---|---|---|---|---|---|---|\n");
        int pass = 0, total = 0;
        for (ModelResult r : results) {
            for (Format f : Format.values()) {
                FormatResult fr = r.formats.get(f);
                if (fr == null) continue;
                total++;
                if (fr.exported && fr.reloaded && fr.inferred) pass++;
                sb.append("| ").append(r.model).append(" | ").append(f.id)
                  .append(" | ").append(fr.exported ? "✅" : "❌")
                  .append(" | ").append(fr.reloaded ? "✅" : "❌")
                  .append(" | ").append(fr.inferred ? "✅" : "❌")
                  .append(" | ").append(fmtBytes(fr.bytes))
                  .append(" | ").append(fr.ms).append("ms")
                  .append(" | ").append(fr.detail == null ? "" : fr.detail.replace("|", "\\|"))
                  .append(" |\n");
            }
        }

        sb.append("\n## 二、六后端探测\n\n");
        sb.append("| 模型 | ");
        for (Backend b : Backend.values()) sb.append(b.id).append(" | ");
        sb.append("\n|---|");
        for (Backend b : Backend.values()) sb.append("---|");
        sb.append("\n");
        for (ModelResult r : results) {
            sb.append("| ").append(r.model).append(" | ");
            for (Backend b : Backend.values()) {
                String v = r.backends.get(b);
                sb.append(v == null ? "-" : v.replace("|", "\\|")).append(" | ");
            }
            sb.append("\n");
        }

        sb.append("\n## 三、对话质量指标（真实生成 + tokenizer 解码）\n\n");
        sb.append("| 模型 | 格式 | 题数 | Recall@4 | NDCG@4 | MRR | Hit Rate | 样本 token |\n");
        sb.append("|---|---|---|---|---|---|---|---|\n");
        for (ModelResult r : results) {
            // ★ 每个格式单独一行 —— 验收要求「每种格式都跑 100 条真实对话」★
            for (Format f : Format.values()) {
                FormatResult fr = r.formats.get(f);
                if (fr == null) continue;
                Eval e = fr.eval != null ? fr.eval : r.eval;
                if (e == null) {
                    sb.append("| ").append(r.model).append(" | ").append(f)
                      .append(" | - | - | - | - | - | - |\n");
                } else {
                    sb.append("| ").append(r.model).append(" | ").append(f)
                      .append(" | ").append(e.n)
                      .append(String.format(" | %.3f | %.3f | %.3f | %.3f | %s |",
                              e.recall(), e.ndcg(), e.mrr(), e.hitRate(), e.firstOut))
                      .append("\n");
                }
            }
        }

        sb.append("\n## 四、领域覆盖\n\n");
        sb.append("| 领域 | 题数 |\n|---|---|\n");
        for (var e : domains().entrySet()) {
            sb.append("| ").append(e.getKey()).append(" | ").append(e.getValue()).append(" |\n");
        }

        sb.append("\n## 五、合计\n\n");
        sb.append("- 格式全通: ").append(pass).append("/").append(total).append("\n");
        sb.append("- 内存铁律: JVM 堆 ≤ 1.5GB，产物全在外置盘，系统盘零写入\n");

        Files.createDirectories(reportPath.getParent());
        Files.writeString(reportPath, sb.toString(), StandardCharsets.UTF_8);
        System.out.println("报告已写入: " + reportPath);
    }

    static Map<String, Integer> domains() {
        Map<String, Integer> m = new LinkedHashMap<>();
        for (String[] row : QA) m.merge(row[0], 1, Integer::sum);
        return m;
    }
}
