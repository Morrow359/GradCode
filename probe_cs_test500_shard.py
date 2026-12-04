# Sharded 500x500 codesearch probe driver.
# Run from ROOT. Usage: python probe_cs_test500_shard.py <gpu> <codet5|codebert> <tag,tag,...>
# Skips any config whose result file already yields a valid MRR (perfect-square line count).
import os, sys, subprocess, json, math
import numpy as np

gpu = sys.argv[1]
which = sys.argv[2] if len(sys.argv) > 2 else 'codet5'
tags = sys.argv[3].split(',') if len(sys.argv) > 3 else []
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
EVAL = './models/codesearch/probe500_eval/%s' % which
ratios = {10: 0.9, 20: 0.8, 30: 0.7, 40: 0.6, 50: 0.5}

allmap = {'None_0': ('None', -1)}
for d, r in ratios.items():
    allmap['leancode_%d' % d] = ('leancode', r)
    allmap['fc_grad_%d' % d] = ('fc_grad', r)

env = os.environ.copy()
env['CUDA_VISIBLE_DEVICES'] = gpu
env['HF_ENDPOINT'] = 'https://hf-mirror.com'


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
        correct = batch[b]
        ranks.append(sum(1 for s in batch if s >= correct))
    return float(np.mean(1.0 / np.array(ranks)))


results = {}
for tag in tags:
    strat, ratio = allmap[tag]
    delp = tag.split('_')[-1]
    outdir = os.path.join(EVAL, strat, delp)
    os.makedirs(outdir, exist_ok=True)
    result = os.path.join(outdir, '0_batch_result.txt')
    prev = mrr_file(result)
    if prev is not None:
        results[tag] = prev
        print('<<< SKIP', tag, 'mrr =', prev, flush=True)
        continue
    cmd = [PY, 'codesearch/run_classifier.py', '--data_dir', DATA, '--model_type', MT,
           '--model_name_or_path', MODEL, '--tokenizer_name', MODEL, '--task_name', 'codesearch', '--output_dir', BASE,
           '--do_predict', '--pred_model_dir', BASE, '--test_file', 'batch_0.txt',
           '--test_result_dir', result, '--max_seq_length', '512',
           '--prune_strategy', strat, '--ratio', str(ratio), '--lang', 'java',
           '--per_gpu_eval_batch_size', '32']
    print('>>> RUN', tag, flush=True)
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    out = (p.stdout or '') + (p.stderr or '')
    with open(os.path.join(outdir, 'run.log'), 'w') as f:
        f.write(out)
    m = mrr_file(result)
    results[tag] = m
    print('<<< RESULT', tag, 'mrr =', m, 'rc=', p.returncode, flush=True)

print('PROBE_CS500_SHARD ' + json.dumps(results), flush=True)
