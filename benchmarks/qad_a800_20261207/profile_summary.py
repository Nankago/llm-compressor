import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

parser = argparse.ArgumentParser(description='Summarize QAD Kineto traces')
parser.add_argument('profile_run', type=Path)
root = parser.parse_args().profile_run
output = {}
for path in sorted((root / 'trace').glob('block-*.json')):
    events = json.loads(path.read_text())['traceEvents']
    counters = Counter()
    duration = defaultdict(float)
    copies = defaultdict(int)
    for event in events:
        if event.get('ph') != 'X':
            continue
        name = event.get('name', '')
        category = event.get('cat', '')
        key = None
        if category == 'user_annotation' and (name.startswith('QAD/') or 'AdamW.step' in name):
            key = name
        elif category == 'cuda_runtime' and ('Synchronize' in name or 'cudaMemcpy' in name):
            key = name
        elif category == 'gpu_memcpy':
            key = name
            copies[key] += event.get('args', {}).get('bytes', 0)
        elif category == 'kernel':
            key = 'GPU kernels'
        elif category == 'cpu_op' and name in ('aten::item', 'aten::_local_scalar_dense', 'aten::_to_copy'):
            key = name
        if key:
            counters[key] += 1
            duration[key] += event['dur']
    output[path.stem] = {
        name: {'count': counters[name], 'ms': round(total / 1000, 4)}
        for name, total in duration.items()
    }
    output[path.stem]['gpu_memcpy_bytes'] = dict(copies)
(root / 'trace-summary.json').write_text(json.dumps(output, indent=2) + '\n')
print(json.dumps(output))
