# Full 1000x1000 codesearch eval for arbitrary grad_table variants (e.g. fused50/fused70).
# Usage: python probe_cs_full_arms.py <gpu> <codet5|codebert> <spec>
#   spec: comma list of variant tokens; a token may be "variant" (all 5 ratios) or
#   "variant:10,20,50" (subset). e.g.  fused50,fused70   or   fused60:40,50
# Run from ROOT (server).
import os, sys, subprocess, json, math
import numpy as np

gpu = sys.argv[1]
which = sys.argv[2]
spec = sys.argv[3]
PY = '/opt/conda/bin/python'
DATA = './data/codesearch/test/java'
if which == 'codet5':
    BASE = './models/codesearch/codet5/probe_base'
    MODEL = 'Salesforce/codet5-base'; MT = 'codet5'
else:
    BASE = './models/codesearch/codebert/base'
    MODEL = 'microsoft/codebert-base'; MT = 'roberta'
EVAL = './models/codesearch/full_eval/%s' % which
ratios = {10: 0.9, 20: 0.8, 30: 0.7, 40: 0.6, 50: 0.5}


def mrr_file(f):
    if not os.path.exists(f):
        return None
    data = [l.strip() for l in open(f, encoding='utf-8', errors='replace') if l.strip()]
    n = len(data); g = int(round(math.sqrt(n)))
    if g * g != n or g == 0:
        return None
    scores = [float(x.split('<CODESPLIT>')[-1]) for x in data]
    ordered = [scores[code * g + doc] for doc in range(g) for code in range(g)]
    ranks = [sum(1 for s in ordered[b*g:(b+1)*g] if s >= ordered[b*g+b]) for b in range(g)]
    return float(np.mean(1.0 / np.array(ranks)))


runs = []
for tok in spec.split(','):
    parts = tok.split(':')
    variant = parts[0]
    ds = [int(x) for x in parts[1].split('/')] if len(parts) > 1 else [10, 20, 30, 40, 50]
    for d in ds:
        runs.append((variant, d, ratios[d]))

results = {}
for variant, d, ratio in runs:
    tag = '%s_%d' % (variant, d)
    outdir = os.path.join(EVAL, variant, str(d))
    os.makedirs(outdir, exist_ok=True)
    result = os.path.join(outdir, '0_batch_result.txt')
    prev = mrr_file(result) if os.path.exists(result) else None
    if prev is not None:
        results[tag] = prev
        print('<<< SKIP', tag, 'mrr =', prev, flush=True)
        continue
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = gpu
    env['HF_ENDPOINT'] = 'https://hf-mirror.com'
    env['GRAD_TABLE_VARIANT'] = variant
    cmd = [PY, 'codesearch/run_classifier.py', '--data_dir', DATA, '--model_type', MT,
           '--model_name_or_path', MODEL, '--tokenizer_name', MODEL, '--task_name', 'codesearch',
           '--output_dir', BASE, '--do_predict', '--pred_model_dir', BASE, '--test_file', 'batch_0.txt',
           '--test_result_dir', result, '--max_seq_length', '512',
           '--prune_strategy', 'grad_table', '--ratio', str(ratio), '--lang', 'java',
           '--per_gpu_eval_batch_size', '32']
    print('>>> RUN', tag, 'ratio=%.1f' % ratio, flush=True)
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    with open(os.path.join(outdir, 'run.log'), 'w') as f:
        f.write((p.stdout or '') + (p.stderr or ''))
    m = mrr_file(result) if os.path.exists(result) else None
    results[tag] = m
    print('<<< RESULT', tag, 'mrr =', m, 'rc=', p.returncode, flush=True)

print('FULLARMS_%s ' % which.upper() + json.dumps(results), flush=True)
