# Ablation driver for the iterative / random-gradient pruning variants on the
# 500x500 codesearch probe. Each arm toggles env FC_GRAD_STEPS / FC_GRAD_RANDOM
# and writes to an isolated directory so existing fc_grad results stay untouched.
# Usage: python probe_cs_ablate500.py <gpu> <codet5|codebert> <spec>
#   spec = comma list of  d:steps:random   e.g.  50:5:0,50:1:1
import os, sys, subprocess, json, math
import numpy as np

gpu = sys.argv[1]
which = sys.argv[2] if len(sys.argv) > 2 else 'codet5'
spec = sys.argv[3] if len(sys.argv) > 3 else '50:5:0,50:1:1'
PY = '/opt/conda/bin/python'
DATA = './data/codesearch/probe500/java'
if which == 'codet5':
    BASE = './models/codesearch/codet5/probe_base'
    MODEL = 'Salesforce/codet5-base'
    MT = 'codet5'
else:
    BASE = './models/codesearch/codebert/base'
    MODEL = 'microsoft/codebert-base'
    MT = 'roberta'
EVAL = './models/codesearch/probe500_eval/%s/ablate' % which
ratios = {10: 0.9, 20: 0.8, 30: 0.7, 40: 0.6, 50: 0.5}

base_env = os.environ.copy()
base_env['CUDA_VISIBLE_DEVICES'] = gpu
base_env['HF_ENDPOINT'] = 'https://hf-mirror.com'


def mrr_file(f):
    if not os.path.exists(f):
        return None
    data = [l.strip() for l in open(f, encoding='utf-8', errors='replace') if l.strip()]
    n = len(data); g = int(round(math.sqrt(n)))
    if g * g != n or g == 0:
        return None
    scores = [float(x.split('<CODESPLIT>')[-1]) for x in data]
    ordered = [scores[code * g + doc] for doc in range(g) for code in range(g)]
    ranks = []
    for b in range(g):
        batch = ordered[b * g:(b + 1) * g]
        ranks.append(sum(1 for s in batch if s >= batch[b]))
    return float(np.mean(1.0 / np.array(ranks)))


results = {}
for part in spec.split(','):
    d, s, rnd = [int(x) for x in part.split(':')]
    tag = 'd%02d_s%d_r%d' % (d, s, rnd)
    outdir = os.path.join(EVAL, tag)
    os.makedirs(outdir, exist_ok=True)
    result = os.path.join(outdir, '0_batch_result.txt')
    prev = mrr_file(result)
    if prev is not None:
        results[tag] = prev
        print('<<< SKIP', tag, 'mrr =', prev, flush=True)
        continue
    env = base_env.copy()
    env['FC_GRAD_STEPS'] = str(s)
    env['FC_GRAD_RANDOM'] = '1' if rnd else '0'
    cmd = [PY, 'codesearch/run_classifier.py', '--data_dir', DATA, '--model_type', MT,
           '--model_name_or_path', MODEL, '--tokenizer_name', MODEL, '--task_name', 'codesearch', '--output_dir', BASE,
           '--do_predict', '--pred_model_dir', BASE, '--test_file', 'batch_0.txt',
           '--test_result_dir', result, '--max_seq_length', '512',
           '--prune_strategy', 'fc_grad', '--ratio', str(ratios[d]), '--lang', 'java',
           '--per_gpu_eval_batch_size', '32']
    print('>>> RUN', tag, '(steps=%d random=%d ratio=%.1f)' % (s, rnd, ratios[d]), flush=True)
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    out = (p.stdout or '') + (p.stderr or '')
    with open(os.path.join(outdir, 'run.log'), 'w') as f:
        f.write(out)
    m = mrr_file(result)
    results[tag] = m
    print('<<< RESULT', tag, 'mrr =', m, 'rc=', p.returncode, flush=True)

print('ABLATE ' + json.dumps(results), flush=True)
