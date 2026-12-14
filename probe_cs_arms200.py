# General arm runner for the retrieval probe (any strategy + data/eval root).
# Usage: python probe_cs_arms200.py <gpu> <codet5|codebert> <data_dir> <eval_root> <spec>
#   spec tokens:  strat:delpct:steps:random
#   e.g.  None:0:-1:-1,leancode:50:0:0,fc_grad:50:5:0
import os, sys, subprocess, json, math
import numpy as np

gpu = sys.argv[1]
which = sys.argv[2]
DATA = sys.argv[3]
EVROOT = sys.argv[4]
spec = sys.argv[5]
PY = '/opt/conda/bin/python'
if which == 'codet5':
    BASE = './models/codesearch/codet5/probe_base'
    MODEL = 'Salesforce/codet5-base'
    MT = 'codet5'
else:
    BASE = './models/codesearch/codebert/base'
    MODEL = 'microsoft/codebert-base'
    MT = 'roberta'
EVAL = os.path.join(EVROOT, which, 'arms')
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


def tag_of(strat, d, steps, rnd, pool, pmode='best'):
    if strat == 'None':
        return 'None'
    if strat == 'leancode':
        return 'lean_d%d' % d
    if strat == 'grad_table':
        if pmode == 'pct':
            return 'gradtabp_d%d' % d
        if pmode == 'score':
            return 'gradsc_d%d' % d
        if pmode == 'scorenorm':
            return 'gradsn_d%d' % d
        if pmode == 'cmargin':
            return 'gradcm_d%d' % d
        if pmode == 'cmarginpct':
            return 'gradcmp_d%d' % d
        if pmode == 'cmarginmag':
            return 'gradcmm_d%d' % d
        if pmode == 'cmarginmagpct':
            return 'gradcmmp_d%d' % d
        if pmode == 'attnalign':
            return 'gata_d%d' % d
        if pmode == 'attnalignpct':
            return 'gatap_d%d' % d
        if pmode == 'attnalignabs':
            return 'gataa_d%d' % d
        if pmode == 'attnalignabspct':
            return 'gataap_d%d' % d
        if pmode in ('prod', 'product'):
            return 'gradpr_d%d' % d
        if pmode == 'max':
            return 'gradmx_d%d' % d
        if pmode == 'min':
            return 'gradmn_d%d' % d
        if pmode == 'noisyor':
            return 'gradno_d%d' % d
        if pmode == 'harmonic':
            return 'gradhm_d%d' % d
        if pmode == 'gated':
            return 'gradgt_d%d' % d
        if pmode.startswith('promote'):
            return 'gradap%s_d%d' % (pmode[len('promote'):], d)
        return 'gradtab_d%d' % d
    if strat == 'fc_grad' and pool:
        if pmode == 'softattn':
            return 'gradpa_d%d' % d
        if pmode == 'softmed':
            return 'gradpm_d%d' % d
        if pmode == 'ig':
            return 'gradig_d%d' % d
        if pmode == 'attn':
            return 'gradat_d%d' % d
        if pmode == 'attnprior':
            return 'gradatp_d%d' % d
        if pmode == 'smooth':
            return 'gradsm_d%d' % d
        if pmode == 'attnstmt':
            return 'gradats_d%d' % d
        if pmode == 'igstmt':
            return 'gradigs_d%d' % d
        if pmode.startswith('shrink'):
            return 'gradsh%s_d%d' % (pmode[len('shrink'):], d)
        return ('gradps_d%d' % d) if pmode in ('soft', 'list') else ('gradpb_d%d' % d)
    return 'grad_d%d_s%d_r%d' % (d, steps, rnd)


results = {}
for tok in spec.split(','):
    parts = tok.split(':')
    strat, d, steps, rnd = parts[0], int(parts[1]), int(parts[2]), int(parts[3])
    pool = int(parts[4]) if len(parts) > 4 else 0
    pmode = parts[5] if len(parts) > 5 else 'best'
    tag = tag_of(strat, d, steps, rnd, pool, pmode)
    ratio = -1 if strat == 'None' else ratios[d]
    outdir = os.path.join(EVAL, tag)
    os.makedirs(outdir, exist_ok=True)
    result = os.path.join(outdir, '0_batch_result.txt')
    prev = mrr_file(result)
    if prev is not None:
        results[tag] = prev
        print('<<< SKIP', tag, 'mrr =', prev, flush=True)
        continue
    env = base_env.copy()
    if strat == 'grad_table' and pmode == 'pct':
        env['GRAD_TABLE_PERCENTILE'] = '1'
    if strat == 'grad_table' and pmode == 'score':
        env['GRAD_TABLE_VARIANT'] = 'score'
    if strat == 'grad_table' and pmode == 'scorenorm':
        env['GRAD_TABLE_VARIANT'] = 'scorenorm'
    if strat == 'grad_table' and pmode == 'cmargin':
        env['GRAD_TABLE_VARIANT'] = 'cmargin'
    if strat == 'grad_table' and pmode == 'cmarginpct':
        env['GRAD_TABLE_VARIANT'] = 'cmargin'
        env['GRAD_TABLE_PERCENTILE'] = '1'
    if strat == 'grad_table' and pmode == 'cmarginmag':
        env['GRAD_TABLE_VARIANT'] = 'cmarginmag'
    if strat == 'grad_table' and pmode == 'cmarginmagpct':
        env['GRAD_TABLE_VARIANT'] = 'cmarginmag'
        env['GRAD_TABLE_PERCENTILE'] = '1'
    if strat == 'grad_table' and pmode == 'attnalign':
        env['GRAD_TABLE_VARIANT'] = 'attnalign'
    if strat == 'grad_table' and pmode == 'attnalignpct':
        env['GRAD_TABLE_VARIANT'] = 'attnalign'
        env['GRAD_TABLE_PERCENTILE'] = '1'
    if strat == 'grad_table' and pmode == 'attnalignabs':
        env['GRAD_TABLE_VARIANT'] = 'attnalignabs'
    if strat == 'grad_table' and pmode == 'attnalignabspct':
        env['GRAD_TABLE_VARIANT'] = 'attnalignabs'
        env['GRAD_TABLE_PERCENTILE'] = '1'
    if strat == 'grad_table' and pmode in ('prod', 'product'):
        env['GRAD_TABLE_VARIANT'] = 'fusedproduct'
    if strat == 'grad_table' and pmode == 'max':
        env['GRAD_TABLE_VARIANT'] = 'fusedmax'
    if strat == 'grad_table' and pmode == 'min':
        env['GRAD_TABLE_VARIANT'] = 'fusedmin'
    if strat == 'grad_table' and pmode == 'noisyor':
        env['GRAD_TABLE_VARIANT'] = 'fusednoisyor'
    if strat == 'grad_table' and pmode == 'harmonic':
        env['GRAD_TABLE_VARIANT'] = 'fusedharmonic'
    if strat == 'grad_table' and pmode == 'gated':
        env['GRAD_TABLE_VARIANT'] = 'fusedgated'
    if strat == 'grad_table' and pmode.startswith('promote'):
        env['GRAD_TABLE_VARIANT'] = 'fused' + pmode
    if strat == 'fc_grad':
        env['FC_GRAD_STEPS'] = str(steps)
        env['FC_GRAD_RANDOM'] = '1' if rnd else '0'
        if pool:
            env['FC_GRAD_POOL'] = '1'
            if pmode == 'softattn':
                env['FC_GRAD_POOL_MODE'] = 'soft'
                env['FC_GRAD_ATTN'] = '1'
            elif pmode == 'softmed':
                env['FC_GRAD_POOL_MODE'] = 'soft'
                env['FC_GRAD_POOL_AGG'] = 'median'
            elif pmode == 'ig':
                env['FC_GRAD_POOL_MODE'] = 'ig'
                env['FC_GRAD_IG'] = '1'
                env['FC_GRAD_IG_STEPS'] = os.environ.get('FC_GRAD_IG_STEPS', '12')
            elif pmode == 'smooth':
                env['FC_GRAD_POOL_MODE'] = 'ig'
                env['FC_GRAD_SMOOTH'] = '1'
                env['FC_GRAD_SMOOTH_K'] = os.environ.get('FC_GRAD_SMOOTH_K', '8')
                env['FC_GRAD_SMOOTH_SIGMA'] = os.environ.get('FC_GRAD_SMOOTH_SIGMA', '0.1')
            elif pmode == 'attnstmt':
                env['FC_GRAD_POOL_MODE'] = 'attn'
                env['FC_GRAD_STMT'] = '1'
            elif pmode == 'igstmt':
                env['FC_GRAD_POOL_MODE'] = 'ig'
                env['FC_GRAD_IG'] = '1'
                env['FC_GRAD_STMT'] = '1'
            elif pmode.startswith('shrink'):
                env['FC_GRAD_POOL_MODE'] = 'shrink'
                env['FC_GRAD_SHRINK_ALPHA'] = str(int(pmode[len('shrink'):]) / 100.0)
                env['FC_GRAD_SHRINK_CACHE'] = os.path.join(EVROOT, 'shrink_cache_%s.pt' % which)
            else:
                env['FC_GRAD_POOL_MODE'] = pmode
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

print('ARMS ' + json.dumps(results), flush=True)
