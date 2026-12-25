#!/usr/bin/env python3
"""Compare Java transformer configuration classes against installed Python transformers.
No models are downloaded; only Config class metadata (model_type, defaults, attribute_map)
is introspected."""
import sys, os, re, glob, json, dataclasses, inspect
sys.path.insert(0, '/home/muller/py-ref-venv/lib/python3.13/site-packages')
import transformers

JDIR = '/home/muller/图片/javacpp-mini-torch-aws/javacpp-mini-torch/pytorch/src/main/java/org/bytedeco/pytorch/llm/transformers/configuration'

# Build python config registry by model_type and by class name
py_by_type, py_by_class = {}, {}
for name in dir(transformers):
    obj = getattr(transformers, name)
    if not (isinstance(obj, type) and name.endswith('Config') and name != 'PretrainedConfig'):
        continue
    mt = getattr(obj, 'model_type', None)
    if mt:
        py_by_type[mt] = obj
    py_by_class[name.lower()] = obj

# Also scan submodules for config classes not re-exported at top-level
for modname in glob.glob(os.path.join(os.path.dirname(transformers.__file__), 'models', '*', 'configuration_*.py')):
    mod = __import__('transformers.models.' + os.path.basename(os.path.dirname(modname)) + '.'
                     + os.path.basename(modname)[:-3], fromlist=['*'])
    for name, obj in vars(mod).items():
        if isinstance(obj, type) and name.endswith('Config') and obj.__module__.startswith('transformers.models'):
            mt = getattr(obj, 'model_type', None)
            if mt and mt not in py_by_type:
                py_by_type[mt] = obj
            py_by_class.setdefault(name.lower(), obj)

def defaults(cls):
    out = {}
    if dataclasses.is_dataclass(cls):
        for f in dataclasses.fields(cls):
            if f.default is not dataclasses.MISSING:
                out[f.name] = f.default
            elif f.default_factory is not dataclasses.MISSING:
                try: out[f.name] = f.default_factory()
                except Exception: pass
    else:
        for k, v in vars(cls).items():
            if not k.startswith('_') and not callable(v) and isinstance(v, (int, float, str, bool, tuple, list)):
                out[k] = v
    return out

def resolve_java_type(name, mt):
    """Return (python class, source)"""
    # try exact class name
    if name.lower() in py_by_class:
        return py_by_class[name.lower()], 'class-name'
    # try model_type
    if mt in py_by_type:
        return py_by_type[mt], 'model-type'
    # common aliases
    aliases = {
        'aya': 'CohereConfig', 'deberta-v2': 'DebertaV2Config', 'deepseek': 'DeepseekConfig',
        'donut-swin': 'DonutSwinConfig', 'gemma3vl': 'Gemma3VLConfig', 'grok': 'GrokConfig',
        'inkling2loop': 'Inkling2LoopConfig', 'musicgensmall': 'MusicgenConfig',
        'phi2': 'PhiConfig', 'phi4': 'Phi4Config', 'pixtral': 'PixtralConfig',
        'qwen2_5vl': 'Qwen2_5VLConfig', 'smollm': 'SmolLmConfig',
    }
    if name.lower() in aliases and aliases[name.lower()].lower() in py_by_class:
        return py_by_class[aliases[name.lower()].lower()], 'alias'
    return None, 'missing'

rows = []
java_dispatch = open(os.path.join(JDIR, 'Config.java')).read()
for p in sorted(glob.glob(JDIR + '/*.java')):
    name = os.path.basename(p)[:-5]
    if name in ('Config', 'GenericConfig'):
        continue
    src = open(p).read()
    m = re.search(r'MODEL_TYPE\s*=\s*"([^"]+)"', src)
    mt = m.group(1) if m else None
    py_cls, how = resolve_java_type(name, mt)
    # find all quoted config keys in Java class
    keys = set(re.findall(r'(?:extra\(\)|base\(\)\.extra\(\))\.get\("([^"]+)"\)', src))
    # also top-level constants
    row = {'java': name, 'java_model_type': mt, 'py_class': py_cls.__name__ if py_cls else None,
           'py_model_type': getattr(py_cls, 'model_type', None) if py_cls else None,
           'match': how, 'java_keys': sorted(keys), 'issues': []}
    if py_cls:
        pd = defaults(py_cls)
        amap = getattr(py_cls, 'attribute_map', {}) or {}
        if mt and getattr(py_cls, 'model_type', None) != mt:
            row['issues'].append(f"model_type mismatch: java={mt} python={py_cls.model_type}")
        for k in keys:
            if k not in pd and k not in amap:
                row['issues'].append(f"unknown key '{k}'")
        # check defaults used in Java fallback
        for val, dk in re.findall(r'to(?:Int|Double|Bool)\([^,]+,\s*([^)]+)\)', src):
            pass
    else:
        row['issues'].append('no Python config class found')
    # check dispatch coverage
    if mt and f'case "{mt}"' not in java_dispatch:
        row['issues'].append(f'model_type "{mt}" not in Config.dispatch')
    rows.append(row)

with open(os.path.join(os.path.dirname(__file__), 'config_audit.json'), 'w') as f:
    json.dump(rows, f, indent=2)

print(f"Audited {len(rows)} Java config classes; {sum(1 for r in rows if r['issues'])} with issues")
for r in rows:
    if r['issues']:
        print(f"  {r['java']:24s} {str(r['java_model_type']):22s} -> {str(r['py_class']):26s} : {'; '.join(r['issues'])}")
