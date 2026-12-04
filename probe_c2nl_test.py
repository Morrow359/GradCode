# Server-side code2nl (summarization) probe test driver.
# Loops None / leancode / fc_grad over keep-ratios, runs the repo's do_test path,
# parses BLEU-4, prints a final JSON. Run from ROOT.
# Usage: python probe_c2nl_test.py <codet5|codebert> <gpu>
import os, sys, subprocess, json, re

model = sys.argv[1]
gpu = sys.argv[2]
PY = '/opt/conda/bin/python'
DATA = './data/code2nl/probe/java'
RATIOS = [0.9, 0.8, 0.7, 0.6, 0.5]

env = os.environ.copy()
env['CUDA_VISIBLE_DEVICES'] = gpu
env['HF_ENDPOINT'] = 'https://hf-mirror.com'

# (strategy, ratio). None baseline once with ratio -1.
runs = [('None', -1)]
for r in RATIOS:
    runs.append(('leancode', r))
    runs.append(('fc_grad', r))

results = {}


def parse_bleu(out):
    # Actual log line: "    bleu-4 = 2.71" (space around '='). Use \s* around [:].
    m = re.findall(r'bleu-4\s*[:=]\s*([0-9]+\.[0-9]+)', out)
    return float(m[-1]) if m else None


if model == 'codet5':
    env['PYTHONPATH'] = 'code2nl/CodeT5'
    outroot = './models/code2nl/codet5/probe'
    for strat, ratio in runs:
        tag = '%s_%.1f' % (strat, ratio)
        resdir = os.path.join(outroot, 'test', tag)
        os.makedirs(resdir, exist_ok=True)
        cmd = [PY, 'code2nl/CodeT5/run_gen.py', '--task', 'summarize', '--sub_task', 'java',
               '--model_type', 'codet5', '--model_name_or_path', 'Salesforce/codet5-base',
               '--config_name', 'Salesforce/codet5-base', '--tokenizer_name', 'Salesforce/codet5-base',
               '--data_dir', DATA, '--cache_path', DATA + '/cache_codet5_test',
               '--output_dir', outroot, '--summary_dir', outroot + '/summary', '--res_dir', resdir,
               '--do_test', '--max_source_length', '256', '--max_target_length', '128',
               '--eval_batch_size', '32', '--beam_size', '5',
               '--prune_strategy', strat, '--ratio', str(ratio)]
        print('>>> RUN', tag, flush=True)
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        out = (p.stdout or '') + (p.stderr or '')
        with open(os.path.join(resdir, 'run.log'), 'w') as f:
            f.write(out)
        b = parse_bleu(out)
        results[tag] = b
        print('<<< RESULT', tag, 'bleu-4 =', b, 'rc=', p.returncode, flush=True)
elif model == 'codebert':
    env['PYTHONPATH'] = 'code2nl/CodeBERT'
    outroot = './models/code2nl/codebert/probe'
    ckpt = os.path.join(outroot, 'checkpoint-best-bleu', 'pytorch_model.bin')
    for strat, ratio in runs:
        tag = '%s_%.1f' % (strat, ratio)
        resdir = os.path.join(outroot, 'test', tag)
        os.makedirs(resdir, exist_ok=True)
        cmd = [PY, 'code2nl/CodeBERT/run.py', '--model_type', 'roberta',
               '--model_name_or_path', 'microsoft/codebert-base', '--config_name', 'microsoft/codebert-base',
               '--tokenizer_name', 'microsoft/codebert-base',
               '--train_filename', DATA + '/train.jsonl', '--dev_filename', DATA + '/valid.jsonl',
               '--test_filename', DATA + '/test.jsonl', '--output_dir', resdir,
               '--do_test', '--load_model_path', ckpt,
               '--max_source_length', '256', '--max_target_length', '128',
               '--eval_batch_size', '32', '--beam_size', '5', '--lang', 'java',
               '--prune_strategy', strat, '--ratio', str(ratio)]
        print('>>> RUN', tag, flush=True)
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        out = (p.stdout or '') + (p.stderr or '')
        with open(os.path.join(resdir, 'run.log'), 'w') as f:
            f.write(out)
        b = parse_bleu(out)
        results[tag] = b
        print('<<< RESULT', tag, 'bleu-4 =', b, 'rc=', p.returncode, flush=True)
else:
    raise SystemExit('unknown model ' + model)

print('PROBE_RESULT ' + json.dumps(results), flush=True)
