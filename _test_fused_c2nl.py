# -*- coding: utf-8 -*-
import os, pickle, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
tmp = tempfile.mkdtemp()
key = 'code2nl_codetbert'
attn = {key: {'a': {'Ġx': 0.10, 'Ġy': 0.20}, 'b': {'Ġz': 0.30}}}
grad = {key: {'a': {'Ġx': 5.00, 'Ġw': 1.00}, 'b': {'Ġz': 0.50}}}
with open(os.path.join(tmp, 'code2nl_codebert_12.pkl'), 'wb') as h:
    pickle.dump(attn, h)
with open(os.path.join(tmp, 'code2nl_codebert_gradscore.pkl'), 'wb') as h:
    pickle.dump(grad, h)

cmd = [sys.executable, os.path.join(HERE, 'codesearch', 'build_fused_table.py'),
       '--model_type', 'roberta', '--task', 'code2nl', '--alpha', '0.5',
       '--weights_dir', tmp]
r = subprocess.run(cmd, capture_output=True, text=True)
print(r.stdout.strip())
if r.returncode != 0:
    print(r.stderr)
    raise SystemExit(1)

out = os.path.join(tmp, 'code2nl_codebert_fused_a50.pkl')
assert os.path.exists(out)
tab = pickle.load(open(out, 'rb'))[key]
allt = set()
for c in tab:
    allt |= set(tab[c])
assert allt == {'Ġx', 'Ġy', 'Ġz', 'Ġw'}, allt
# 'Ġy' only in attn -> keeps attn rank; 'Ġw' only in grad -> keeps grad rank
assert 0.0 <= tab['a']['Ġy'] <= 1.0 and 0.0 <= tab['a']['Ġw'] <= 1.0
print('FUSED_C2NL_BUILDER OK cats=%d n_tokens=%d' % (len(tab), len(allt)))
