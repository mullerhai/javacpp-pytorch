/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.peft.tuners;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDict;
import org.bytedeco.pytorch.llm.peft.PeftConfig;
import org.bytedeco.pytorch.llm.peft.PeftType;
import org.bytedeco.pytorch.llm.peft.PeftWarning;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Java analog of HuggingFace {@code peft.tuners.tuners_utils.BaseTuner}.
 *
 * <p>Walks a host model, identifies target modules matching the configuration,
 * and replaces each with a tuner-layer subclass via {@link #_createNewLayer}.
 * Concrete tuners (Lora, IA3, OFT, etc.) extend this base and override the
 * layer-construction hook.
 */
public abstract class BaseTuner extends Module {

    protected final Module model;
    protected final Map<String, PeftConfig> peftConfig;
    protected final String activeAdapter;
    protected final String prefix;

    protected final Map<String, BaseTunerLayer> tunerLayers = new LinkedHashMap<>();
    protected final List<Pattern> targetPatterns = new ArrayList<>();
    protected final List<Pattern> targetSuffixPatterns = new ArrayList<>();
    protected final List<Pattern> excludePatterns = new ArrayList<>();
    protected final List<Integer> layers = new ArrayList<>(java.util.Arrays.asList(-1));
    protected Object targetModulesSpec;
    protected BaseTuner(Module model, Map<String, PeftConfig> peftConfig, String adapterName, String prefix) {
        super();
        this.model = model;
        this.peftConfig = peftConfig;
        this.activeAdapter = adapterName;
        this.prefix = prefix;
    }

    public void injectAdapter() {
        PeftConfig cfg = peftConfig.get(activeAdapter);
        Map<String, Object> keyList = _checkTargetModuleExists(cfg);
        keyList = _checkMatch(cfg, keyList);
        targetModulesSpec = keyList.get("target_modules");
        for (Object key : toStringList(keyList.get("target_modules"))) {
            targetPatterns.add(compilePattern(String.valueOf(key)));
            targetSuffixPatterns.add(compileSuffixPattern(String.valueOf(key)));
        }
        for (Object key : toStringList(keyList.get("exclude_modules"))) {
            excludePatterns.add(compilePattern(String.valueOf(key)));
        }
        layers.clear();
        layers.addAll(resolveLayersToTransform(cfg));
        // ★ Freeze the BASE model FIRST, then inject, then re-enable the
        //   adapter's own parameters.
        //
        //   The previous order was: inject → freeze everything reachable from
        //   model.modules(). But the injected adapter layers are registered
        //   *inside* the model, so that sweep also froze lora_A / lora_B /
        //   the VeRA scalings … → getNbTrainableParameters() reported 0 and
        //   the "adapter fine-tune" was secretly a no-op.
        _freezeBaseModel();
        _createAndReplace(cfg);
        _unfreezeAdapter();
    }

    /**
     * Freezes every parameter of the base model (before the adapters are
     * injected, so the adapter's own parameters do not exist yet).
     */
    protected void _freezeBaseModel() {
        if (model.modules() == null) return;
        org.bytedeco.pytorch.nn.modules.container.SharedModuleVector mods = model.modules();
        long n = mods.size();
        for (long i = 0; i < n; i++) {
            Module m = mods.get(i);
            if (m == null || m.parameters() == null) continue;
            org.bytedeco.pytorch.TensorVector ps = m.parameters();
            long pn = ps.size();
            for (long j = 0; j < pn; j++) {
                Tensor p = ps.get(j);
                if (p != null) p.requires_grad_(false);
            }
        }
    }

    /**
     * Re-enables the gradient on the adapter's own parameters, which the base
     * freeze sweep would otherwise have turned off.
     */
    protected void _unfreezeAdapter() {
        for (BaseTunerLayer l : tunerLayers.values()) {
            for (Module m : l.adapterModules()) {
                if (m == null || m.parameters() == null) continue;
                org.bytedeco.pytorch.TensorVector ps = m.parameters();
                long pn = ps.size();
                for (long j = 0; j < pn; j++) {
                    Tensor p = ps.get(j);
                    if (p != null) p.requires_grad_(true);
                }
            }
        }
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    protected void _createAndReplace(PeftConfig cfg) {
        StringSharedModuleDict nm = model.named_modules();
        // ★ 必须用 keys()（返回 key 的拷贝）★
        // nm.get(i) 返回的是 item 的临时副本，其 key() 指针指向已被销毁的
        // 内部 std::string，getString() 会得到 null。
        List<String> names = new ArrayList<>();
        org.bytedeco.pytorch.StringVector keys = nm.keys();
        long n = keys.size();
        for (long i = 0; i < n; i++) {
            // ★ 根模块的 key 是空串（返回 NULL 指针），必须跳过 ★
            org.bytedeco.javacpp.BytePointer bp = keys.get(i);
            if (bp == null || bp.isNull()) continue;
            String k = bp.getString();
            if (k == null || k.isEmpty()) continue;
            names.add(k);
        }
        for (String name : names) {
            Module raw = nm.get(name);
            if (raw == null) continue;
            // ★ named_modules().get() hands back a BARE Module wrapper, so
            //   `target instanceof LinearImpl` was ALWAYS false and every
            //   `_createNewLayer` returned null → no adapter was ever
            //   injected. ModuleAsHelper.recover() restores the concrete
            //   *Impl type (or the user's Java subclass) via the C++
            //   dynamic_cast / peer registry.
            Module target = org.bytedeco.pytorch.nn.ModuleAsHelper.recover(raw);
            if (target == null) continue;
            if (!_checkTargetModuleExists(name)) continue;
            if (!_checkLayerIndex(name)) continue;
            if (!_checkMatchPattern(name)) continue;
            BaseTunerLayer newLayer = _createNewLayer(cfg, activeAdapter, name, target);
            if (newLayer == null) continue;
            String parentPath = parentPath(name);
            String leafName = leafName(name);
            // ★ The parent of a root-level module is the model itself. The old
            //   code did `if (parentPath.isEmpty()) continue;`, which silently
            //   dropped every adapter whose target sat directly on the root
            //   module — the adapter was then a pure no-op.
            Module parent = parentPath.isEmpty() ? model
                    : org.bytedeco.pytorch.nn.ModuleAsHelper.recover(nm.get(parentPath));
            if (parent == null) continue;
            // ★ The slot is already occupied by the base layer (e.g. "q_proj").
            //   register_module() refuses to overwrite an existing entry, so we
            //   must unregister first and then register the adapter. The base
            //   layer itself is kept alive by the adapter's `baseLayer`
            //   reference, so nothing is lost.
            try { parent.unregister_module(leafName); } catch (Exception ignored) {}
            parent.register_module(leafName, newLayer);
            tunerLayers.put(name, newLayer);
        }
        _postProcess(cfg);
    }

    protected abstract BaseTunerLayer _createNewLayer(PeftConfig cfg, String adapterName,
                                                       String targetName, Module target);

    public static Pattern compilePattern(String key) {
        if (key == null || key.isEmpty()) return Pattern.compile(".*");
        if (key.equals("all-linear")) return Pattern.compile(".*linear.*");
        String regex = key.replace(".", "\\.").replace("**", ".*").replace("*", "[^.]*");
        return Pattern.compile("^" + regex + "$");
    }

    /**
     * Compiles the <b>suffix</b> variant of a target-module pattern.
     *
     * <p>Mirrors HF PEFT's {@code check_target_module_exists}, which accepts a
     * target when either</p>
     *
     * <pre>
     *   re.fullmatch(target_module, key)              # exact full-name match
     *   re.fullmatch(f".*\.{target_module}", key)     # suffix match
     * </pre>
     *
     * <p><b>Why this matters.</b> A real model's module names are fully
     * qualified — {@code model.layers.0.self_attn.q_proj} — while users
     * configure the short name {@code q_proj}. With only the anchored
     * full-name pattern, <b>no target was ever matched</b> and the adapter
     * silently injected nothing.</p>
     */
    public static Pattern compileSuffixPattern(String key) {
        if (key == null || key.isEmpty()) return Pattern.compile(".*");
        if (key.equals("all-linear")) return Pattern.compile(".*linear.*");
        String regex = key.replace(".", "\\.").replace("**", ".*").replace("*", "[^.]*");
        // Strip the anchors the anchored pattern carries and prepend the
        // "any prefix" part.
        if (regex.startsWith("^")) regex = regex.substring(1);
        if (regex.endsWith("$")) regex = regex.substring(0, regex.length() - 1);
        return Pattern.compile(".*\\." + regex);
    }

    protected static List<String> toStringList(Object o) {
        if (o == null) return new ArrayList<>();
        if (o instanceof List) return new ArrayList<>((List<String>) o);
        // ★ A String[] (as IA3Config returns) must be handled as an array of
        //   names, not stringified as "[Ljava.lang.String;@1a2b3c". The old
        //   code produced a garbage regex and the injection threw a
        //   PatternSyntaxException — so IA3 injection crashed outright.
        if (o instanceof String[]) {
            List<String> out = new ArrayList<>();
            for (String s : (String[]) o) if (s != null) out.add(s);
            return out;
        }
        if (o instanceof Object[]) {
            List<String> out = new ArrayList<>();
            for (Object e : (Object[]) o) if (e != null) out.add(String.valueOf(e));
            return out;
        }
        return new ArrayList<>(java.util.Arrays.asList(String.valueOf(o)));
    }

    protected boolean _checkTargetModuleExists(String name) {
        // Exact (anchored) full-name match first.
        for (Pattern p : targetPatterns) {
            if (p.matcher(name).find()) return true;
        }
        // Then the suffix match, which is what makes the short target names
        // ("q_proj") work against fully-qualified module names
        // ("model.layers.0.self_attn.q_proj").
        for (Pattern p : targetSuffixPatterns) {
            if (p.matcher(name).find()) return true;
        }
        return false;
    }

    protected boolean _checkMatchPattern(String name) {
        for (Pattern p : excludePatterns) {
            if (p.matcher(name).find()) return false;
        }
        return true;
    }
    protected boolean _checkLayerIndex(String name) {
        if (layers == null || layers.isEmpty()) return true;
        Integer idx = parseLayerIndex(name);
        if (idx == null) return false;
        return layers.contains(idx);
    }

    public static Integer parseLayerIndex(String name) {
        Matcher m = Pattern.compile(".*\\.layers\\.(\\d+)\\..*").matcher(name);
        if (m.find()) return Integer.parseInt(m.group(1));
        return null;
    }

    @SuppressWarnings("unchecked")
    protected List<Integer> resolveLayersToTransform(PeftConfig cfg) {
        Object ltt = null;
        try { ltt = cfg.getClass().getMethod("layersToTransform").invoke(cfg); } catch (Exception ignored) {}
        if (ltt == null) return new ArrayList<>();
        if (ltt instanceof Number) {
            int k = ((Number) ltt).intValue();
            List<Integer> result = new ArrayList<>();
            int maxLayers = maxLayerIndex() + 1;
            for (int i = k; i < maxLayers; i++) result.add(i);
            return result;
        }
        if (ltt instanceof List) return new ArrayList<>((List<Integer>) ltt);
        throw new IllegalArgumentException("layersToTransform must be int, list, or null");
    }

    protected int maxLayerIndex() {
        StringSharedModuleDict nm = model.named_modules();
        int max = 0;
        // ★ 用 keys()（拷贝），不能用 nm.get(i).key()（临时副本的指针会失效）★
        org.bytedeco.pytorch.StringVector keys = nm.keys();
        long n = keys.size();
        for (long i = 0; i < n; i++) {
            org.bytedeco.javacpp.BytePointer bp = keys.get(i);
            if (bp == null || bp.isNull()) continue;
            Integer k = parseLayerIndex(bp.getString());
            if (k != null && k > max) max = k;
        }
        return max;
    }

    @SuppressWarnings("unchecked")
    protected Map<String, Object> _checkTargetModuleExists(PeftConfig cfg) {
        Object tm = null;
        try { tm = cfg.getClass().getMethod("targetModules").invoke(cfg); } catch (Exception ignored) {}
        if (tm == null) {
            throw new IllegalArgumentException("target_modules must be specified");
        }
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("target_modules", tm);
        try { result.put("exclude_modules", cfg.getClass().getMethod("excludeModules").invoke(cfg)); } catch (Exception ignored) {}
        if ("all-linear".equals(tm)) {
            result.put("target_modules", new ArrayList<>(java.util.Arrays.asList("all-linear")));
        }
        return result;
    }

    protected Map<String, Object> _checkAndConstructTargetModules(PeftConfig cfg) {
        return _checkTargetModuleExists(cfg);
    }

    @SuppressWarnings("unchecked")
    protected Map<String, Object> _checkMatch(PeftConfig cfg, Map<String, Object> keyList) {
        Object rp = null, ap = null;
        try {
            try { rp = cfg.getClass().getMethod("rankPattern").invoke(cfg); } catch (NoSuchMethodException ignored) {}
            try { ap = cfg.getClass().getMethod("alphaPattern").invoke(cfg); } catch (NoSuchMethodException ignored) {}
        } catch (Exception ignored) {}
        if (rp != null && ap != null) {
            List<String> matched = new ArrayList<>();
            for (Object k : toStringList(keyList.get("target_modules"))) {
                Pattern p = compilePattern(String.valueOf(k));
                if (matchesAnyPattern(p, rp) || matchesAnyPattern(p, ap)) matched.add(String.valueOf(k));
            }
            if (matched.isEmpty()) {
                new PeftWarning("rank_pattern/alpha_pattern did not match any target module");
            }
        }
        return keyList;
    }

    @SuppressWarnings("unchecked")
    private static boolean matchesAnyPattern(Pattern p, Object patternDict) {
        if (patternDict == null) return false;
        if (patternDict instanceof Map) {
            for (Object key : ((Map<String, ?>) patternDict).keySet()) {
                if (p.matcher(String.valueOf(key)).find()) return true;
            }
        }
        return false;
    }

    protected void _freezeAdapter() {
        if (model.modules() == null) return;
        org.bytedeco.pytorch.nn.modules.container.SharedModuleVector mods = model.modules();
        long n = mods.size();
        for (long i = 0; i < n; i++) {
            Module m = mods.get(i);
            if (m instanceof BaseTunerLayer) continue;
            if (m.parameters() == null) continue;
            org.bytedeco.pytorch.TensorVector ps = m.parameters();
            long pn = ps.size();
            for (long j = 0; j < pn; j++) {
                Tensor p = ps.get(j);
                if (p != null) p.requires_grad_(false);
            }
        }
    }

    protected void _postProcess(PeftConfig cfg) {
        // no-op default
    }

    public static String parentPath(String name) {
        int idx = name.lastIndexOf('.');
        return idx < 0 ? "" : name.substring(0, idx);
    }

    public static String leafName(String name) {
        int idx = name.lastIndexOf('.');
        return idx < 0 ? name : name.substring(idx + 1);
    }

    public List<Tensor> trainableParameters() {
        List<Tensor> out = new ArrayList<>();
        for (BaseTunerLayer l : tunerLayers.values()) {
            for (Module m : l.adapterModules()) {
                if (m == null || m.parameters() == null) continue;
                org.bytedeco.pytorch.TensorVector ps = m.parameters();
                long pn = ps.size();
                for (long j = 0; j < pn; j++) {
                    Tensor p = ps.get(j);
                    if (p != null && p.requires_grad()) out.add(p);
                }
            }
        }
        return out;
    }

    public long[] getNbTrainableParameters() {
        long trainable = 0, total = 0;
        for (BaseTunerLayer l : tunerLayers.values()) {
            for (Module m : l.adapterModules()) {
                if (m == null || m.parameters() == null) continue;
                org.bytedeco.pytorch.TensorVector ps = m.parameters();
                long pn = ps.size();
                for (long j = 0; j < pn; j++) {
                    Tensor p = ps.get(j);
                    if (p != null) {
                        total += p.numel();
                        if (p.requires_grad()) trainable += p.numel();
                    }
                }
            }
        }
        return new long[]{trainable, total};
    }

    public Module model() { return model; }
    public Map<String, BaseTunerLayer> tunerLayers() { return tunerLayers; }
    public Map<String, PeftConfig> peftConfig() { return peftConfig; }
    public String activeAdapter() { return activeAdapter; }
    public String prefix() { return prefix; }
    public PeftType peftType() {
        return peftConfig.get(activeAdapter).peftType();
    }
}