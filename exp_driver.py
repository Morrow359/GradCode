# Server-side orchestrator for the small-scale codesearch comparison.
# Modes: smoke | train | test | all
# Run with /opt/conda/bin/python from anywhere; it cd's into the LeanCode root.
import os, sys, subprocess, time, math, json

ROOT = os.path.expanduser('~/信息检索实验/雨辰的实验/LeanCode')
PY = '/opt/conda/bin/python'
MODEL = 'microsoft/codebert-base'
BASE = './models/codesearch/codebert/base'
G = int(os.environ.get('DC_G', '100'))
EVAL_BS = os.environ.get('DC_EVAL_BS', '32')
TRAIN_BS = os.environ.get('DC_TRAIN_BS', '16')
TRAIN_EVAL_BS = os.environ.get('DC_TRAIN_EVAL_BS', '16')
EPOCHS = os.environ.get('DC_EPOCHS', '3')
STRATS = os.environ.get('DC_STRATS', 'None,leancode,fc_leancode,fc_grad').split(',')
RATIOS = [(10, 0.9), (20, 0.8), (30, 0.7), (40, 0.6), (50, 0.5)]
RESULTS = os.path.join(ROOT, 'models', 'codesearch', 'codebert', 'results.tsv')


def run(cmd):
    print('\n>>> ' + cmd, flush=True)
    t = time.time()
    p = subprocess.run(cmd, shell=True, cwd=ROOT, executable='/bin/bash')
    print('<<< exit=%d  %.0fs' % (p.returncode, time.time() - t), flush=True)
    return p.returncode


def train(train_file, dev_file, out, epochs):
    cmd = (f'{PY} codesearch/run_classifier.py --model_type roberta '
           f'--tokenizer_name {MODEL} --model_name_or_path {MODEL} '
           f'--task_name codesearch --do_train --do_eval --prune_strategy None '
           f'--output_dir {out} --data_dir ./data/codesearch/train_valid/java '
           f'--train_file {train_file} --dev_file {dev_file} --max_seq_length 512 '
           f'--per_gpu_train_batch_size {TRAIN_BS} --per_gpu_eval_batch_size {TRAIN_EVAL_BS} '
           f'--learning_rate 1e-5 --num_train_epochs {epochs} --lang java '
           f'--gradient_accumulation_steps 1 --overwrite_output_dir')
    return run(cmd)


def test_one(strat, tag, ratio):
    outdir = f'{BASE}/{strat}/{tag}'
    os.makedirs(os.path.join(ROOT, outdir), exist_ok=True)
    cmd = (f'{PY} codesearch/run_classifier.py --model_type roberta '
           f'--tokenizer_name {MODEL} --model_name_or_path {MODEL} '
           f'--task_name codesearch --do_predict --prune_strategy {strat} '
           f'--output_dir {outdir} --pred_model_dir {BASE}/checkpoint-best '
           f'--test_result_dir {outdir}/0_batch_result.txt '
           f'--data_dir ./data/codesearch/test/java --test_file batch_0.txt '
           f'--per_gpu_eval_batch_size {EVAL_BS} --learning_rate 1e-5 --ratio {ratio}')
    return run(cmd)


def compute_mrr(path):
    with open(path, encoding='utf-8') as f:
        data = [ln.strip() for ln in f]
    n = len(data)
    g = int(round(math.sqrt(n)))
    if g * g != n:
        raise RuntimeError('result %s has %d lines, not a square' % (path, n))
    ordered = []
    for doc_index in range(g):
        for code_index in range(g):
            ordered.append(data[code_index * g + doc_index])
    ranks = []
    for b in range(g):
        batch = ordered[b * g:(b + 1) * g]
        correct = float(batch[b].split('<CODESPLIT>')[-1])
        scores = [float(x.split('<CODESPLIT>')[-1]) for x in batch]
        ranks.append(sum(1 for s in scores if s >= correct))
    return sum(1.0 / r for r in ranks) / len(ranks), g


def record(name, tag, mrr):
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    header = not os.path.exists(RESULTS)
    with open(RESULTS, 'a', encoding='utf-8') as f:
        if header:
            f.write('strategy\tdel_pct\tmrr\n')
        f.write('%s\t%s\t%.5f\n' % (name, tag if tag else '0', mrr))
    print('RESULT %-10s %-4s MRR=%.5f' % (name, tag or '0', mrr), flush=True)


def do_test():
    for strat in STRATS:
        if strat == 'None':
            rc = test_one('None', '0', -1)
            if rc == 0 and os.path.exists(os.path.join(ROOT, BASE, 'None', '0', '0_batch_result.txt')):
                m, g = compute_mrr(os.path.join(ROOT, BASE, 'None', '0', '0_batch_result.txt'))
                record('None', '0', m)
        else:
            for pct, r in RATIOS:
                rc = test_one(strat, str(pct), r)
                rf = os.path.join(ROOT, BASE, strat, str(pct), '0_batch_result.txt')
                if rc == 0 and os.path.exists(rf):
                    m, g = compute_mrr(rf)
                    record(strat, str(pct), m)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    print('MODE', mode, 'G', G, 'STRATS', STRATS, flush=True)
    if mode in ('smoke',):
        train('train_smoke.txt', 'valid_smoke.txt', BASE + '_smoke', 1)
    elif mode in ('train',):
        train('train.txt', 'valid.txt', BASE, EPOCHS)
    elif mode in ('test',):
        do_test()
    elif mode in ('all',):
        train('train.txt', 'valid.txt', BASE, EPOCHS)
        do_test()
    print('DONE', mode, flush=True)


if __name__ == '__main__':
    main()
