# -*- coding: utf-8 -*-
"""Server-side code2nl fused comparison driver.

Runs None (once) + leancode (5 ratios) + grad_table (5 ratios) via the repo's
do_test path, parses BLEU-4, and prints a final JSON. Existing result.txt dirs are
reused (cached) so re-runs are cheap. Run from ROOT.

Usage: python probe_c2nl_fused.py <codet5|codebert> <gpu>
"""
import os, sys, subprocess, json, re

model = sys.argv[1]
gpu = sys.argv[2]
PY = '/opt/conda/bin/python'
DATA = './data/code2nl/probe/java'
RATIOS = [0.9, 0.8, 0.7, 0.6, 0.5]
ALPHA = int(os.environ.get('C2NL_ALPHA', '50'))

env = os.environ.copy()
env['CUDA_VISIBLE_DEVICES'] = gpu
env['HF_ENDPOINT'] = 'https://hf-mirror.com'
env['C2NL_ALPHA'] = str(ALPHA)

runs = [('None', -1)]
for r in RATIOS:
    runs.append(('leancode', r))
for r in RATIOS:
    runs.append(('grad_table', r))

results = {}


def parse_bleu(out):
    m = re.findall(r'bleu-4\s*[:=]\s*([0-9]+\.[0-9]+)', out)
    return float(m[-1]) if m else None


def tag_of(strat, ratio):
    if strat == 'None':
        return 'None_-1.0'
    return '%s_%.1f' % (strat, ratio)


def run_codebert(resdir, strat, ratio):
    ckpt = os.path.join(outroot, 'checkpoint-best-bleu', 'pytorch_model.bin')
    cmd = [PY, 'code2nl/CodeBERT/run.py', '--model_type', 'roberta',
           '--model_name_or_path', 'microsoft/codebert-base', '--config_name', 'microsoft/codebert-base',
           '--tokenizer_name', 'microsoft/codebert-base',
           '--train_filename', DATA + '/train.jsonl', '--dev_filename', DATA + '/valid.jsonl',
           '--test_filename', DATA + '/test.jsonl', '--output_dir', resdir,
           '--do_test', '--load_model_path', ckpt,
           '--max_source_length', '256', '--max_target_length', '128',
           '--eval_batch_size', '32', '--beam_size', '5', '--lang', 'java',
           '--prune_strategy', strat, '--ratio', str(ratio)]
    return cmd


def run_codet5(resdir, strat, ratio):
    cmd = [PY, 'code2nl/CodeT5/run_gen.py', '--task', 'summarize', '--sub_task', 'java',
           '--model_type', 'codet5', '--model_name_or_path', 'Salesforce/codet5-base',
           '--config_name', 'Salesforce/codet5-base', '--tokenizer_name', 'Salesforce/codet5-base',
           '--data_dir', DATA, '--cache_path', DATA + '/cache_codet5_test',
           '--output_dir', outroot, '--summary_dir', outroot + '/summary', '--res_dir', resdir,
           '--do_test', '--max_source_length', '256', '--max_target_length', '128',
           '--eval_batch_size', '32', '--beam_size', '5',
           '--prune_strategy', strat, '--ratio', str(ratio)]
    return cmd


if model == 'codet5':
    env['PYTHONPATH'] = 'code2nl/CodeT5'
    outroot = './models/code2nl/codet5/probe'
    build = run_codet5
elif model == 'codebert':
    env['PYTHONPATH'] = 'code2nl/CodeBERT'
    outroot = './models/code2nl/codebert/probe'
    build = run_codebert
else:
    raise SystemExit('unknown model ' + model)

for strat, ratio in runs:
    tag = tag_of(strat, ratio)
    resdir = os.path.join(outroot, 'test', tag)
    os.makedirs(resdir, exist_ok=True)
    rt = os.path.join(resdir, 'result.txt')
    if os.path.exists(rt):
        txt = open(rt, encoding='utf-8', errors='replace').read()
        b = parse_bleu(txt)
        if b is not None:
            results[tag] = b
            print('<<< CACHED', tag, 'bleu-4 =', b, flush=True)
            continue
    cmd = build(resdir, strat, ratio)
    print('>>> RUN', tag, flush=True)
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    out = (p.stdout or '') + (p.stderr or '')
    with open(os.path.join(resdir, 'run.log'), 'w') as f:
        f.write(out)
    b = parse_bleu(out)
    results[tag] = b
    print('<<< RESULT', tag, 'bleu-4 =', b, 'rc=', p.returncode, flush=True)

print('C2NL_FUSED_RESULT ' + json.dumps(results), flush=True)
