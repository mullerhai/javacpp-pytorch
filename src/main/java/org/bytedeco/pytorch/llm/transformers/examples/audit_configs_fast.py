#!/usr/bin/env python3
"""Fast AST-based audit of Java transformer configs vs Python transformers (5.27.1).
No model downloads, no heavy module imports."""
import sys, os, re, glob, json, ast
sys.path.insert(0, '/home/muller/py-ref-venv/lib/python3.13/site-packages')
import transformers

JDIR = '/home/muller/图片/javacpp-mini-torch-aws/javacpp-mini-torch/pytorch/src/main/java/org/bytedeco/pytorch/llm/transformers/configuration'
PYMODELS = os.path.join(os.path.dirname(transformers.__file__), 'models')

py_by_class, py_by_type = {}, {}
for path in glob.glob(PYMODELS + '/*/configuration_*.py'):
    try:
        tree = ast.parse(open(path, encoding='utf-8').read())
    except Exception:
        continue
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or not node.name.endswith('Config'):
            continue
        fields, types, amap = {}, {}, {}
        for st in node.body:
            if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                name = st.target.id
                if st.value is not None:
                    try: fields[name] = ast.literal_eval(st.value)
                    except Exception: fields[name] = '<expr>'
                types[name] = ast.unparse(st.annotation)
            elif isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                name = st.targets[0].id
                if name in ('model_type', 'attribute_map', 'base_config_key'):
                    try:
                        v = ast.literal_eval(st.value)
                        if name == 'model_type': types['__model_type__'] = v
                        elif name == 'attribute_map': amap = v
                    except Exception: pass
        mt = types.get('__model_type__')
        info = {'name': node.name, 'model_type': mt, 'fields': fields,
                'field_types': types, 'attribute_map': amap, 'file': path}
        py_by_class[node.name.lower()] = info
        if mt: py_by_type[mt] = info

ALIASES = {
    'aya': 'AyaConfig', 'deberta-v2': 'DebertaV2Config', 'deepseek': 'DeepseekConfig',
    'donut-swin': 'DonutSwinConfig', 'gemma3vl': 'Gemma3VLConfig', 'grok': 'GrokConfig',
    'inkling2loop': 'Inkling2LoopConfig', 'musicgensmall': 'MusicgenConfig',
    'phi2': 'PhiConfig', 'phi4': 'Phi4Config', 'pixtral': 'PixtralConfig',
    'qwen2_5vl': 'Qwen2_5VLConfig', 'smollm': 'SmolLmConfig',
}

def find_py(name, mt):
    if name.lower() in py_by_class: return py_by_class[name.lower()], 'class-name'
    if mt and mt in py_by_type: return py_by_type[mt], 'model-type'
    if name.lower() in ALIASES and ALIASES[name.lower()].lower() in py_by_class:
        return py_by_class[ALIASES[name.lower()].lower()], 'alias'
    return None, 'missing'

rows = []
dispatch = open(os.path.join(JDIR, 'Config.java')).read()
for p in sorted(glob.glob(JDIR + '/*.java')):
    name = os.path.basename(p)[:-5]
    if name in ('Config', 'GenericConfig'): continue
    src = open(p).read()
    m = re.search(r'MODEL_TYPE\s*=\s*"([^"]+)"', src)
    mt = m.group(1) if m else None
    py, how = find_py(name, mt)
    keys = sorted(set(re.findall(r'(?:extra\(\)|base\(\)\.extra\(\))\.get\("([^"]+)"\)', src)))
    row = {'java': name, 'java_model_type': mt, 'py_class': py['name'] if py else None,
           'py_model_type': py['model_type'] if py else None, 'match': how,
           'java_keys': keys, 'py_fields': sorted(py['fields']) if py else [],
           'issues': []}
    if py:
        known = set(py['fields']) | set(py['attribute_map']) | {'model_type', 'architectures', 'transformers_version', 'dtype', 'torch_dtype'}
        if mt and py['model_type'] and mt != py['model_type']:
            row['issues'].append(f"model_type mismatch java={mt} python={py['model_type']}")
        for k in keys:
            if k not in known: row['issues'].append(f"unknown key '{k}'")
        # detect missing fields from python that are commonly accessed via extra() in Java
    else:
        row['issues'].append('no matching Python config class')
    if mt and f'case "{mt}"' not in dispatch:
        row['issues'].append(f'not in Config.dispatch')
    rows.append(row)

json.dump(rows, open(os.path.join(os.path.dirname(__file__), 'config_audit.json'), 'w'), indent=2)
print(f'Python config classes found: {len(py_by_class)}; Java configs audited: {len(rows)}; with issues: {sum(1 for r in rows if r["issues"])}')
for r in rows:
    if r['issues']:
        print(f"  {r['java']:24s} {str(r['java_model_type']):22s} -> {str(r['py_class']):26s} : {'; '.join(r['issues'])}")
