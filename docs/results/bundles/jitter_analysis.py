# Compare refinement decisions and outputs between I/O-timing seeds (step 3 of the bundle study)
import json, os, math
L = 'logs'
def load(p): return json.load(open(p)) if os.path.exists(p) else None
pairs = {'whole': ('F_whole.json', 'F_whole_steps.json'), 'chunked': ('J0_chunked.json', 'J0_chunked_steps.json'), 'bundles4': ('J0_bundles4.json', 'J0_bundles4_steps.json')}
out = {}
for pol, (l0, s0) in pairs.items():
    d0, st0 = load(f'{L}/{l0}'), load(f'{L}/{s0}')
    if d0 is None or st0 is None: continue
    rows = []
    for seed in (1, 2):
        d1, st1 = load(f'{L}/J{seed}_{pol}.json'), load(f'{L}/J{seed}_{pol}_steps.json')
        if d1 is None or st1 is None: continue
        tot = diff = steps_diff = 0
        for s in range(min(len(d0), len(d1))):
            sd = False
            for l in range(len(d0[s])):
                a = dict(map(tuple, d0[s][l])); b = dict(map(tuple, d1[s][l]))
                for e in set(a) | set(b):
                    tot += 1
                    if a.get(e, 0) != b.get(e, 0):
                        diff += 1; sd = True
            steps_diff += sd
        n = min(len(st0), len(st1))
        dlp = [abs(st0[i][0] - st1[i][0]) for i in range(n)]
        nll0 = -sum(st0[i][0] for i in range(n)) / n; nll1 = -sum(st1[i][0] for i in range(n)) / n
        rows.append({'seed': seed, 'decisions_changed': diff / tot, 'steps_with_any_change': steps_diff / len(d0),
                     'mean_abs_dlogprob': sum(dlp) / n, 'steps_dlogprob_gt_0.1': sum(x > 0.1 for x in dlp) / n,
                     'ppl_jitter0_all_steps': math.exp(nll0), 'ppl_seed_all_steps': math.exp(nll1)})
    out[pol] = rows
# free-running generation: token agreement with the no-jitter run
for pol in ('whole', 'chunked', 'bundles4'):
    g0 = load(f'{L}/G_{pol}_j0_s1.json')
    if g0 is None: continue
    for s in (1, 2):
        g1 = load(f'{L}/G_{pol}_j0.4_s{s}.json')
        if g1 is None: continue
        same = sum(a == b for a, b in zip(g0, g1))
        firsts = []
        for a, b in zip(g0, g1):
            k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))
            firsts.append(k)
        tok = sum(x == y for a, b in zip(g0, g1) for x, y in zip(a, b)) / sum(len(a) for a in g0)
        out.setdefault('gen_' + pol, []).append({'seed': s, 'identical_sequences': f'{same}/{len(g0)}', 'first_divergence': firsts, 'token_agreement': tok})
# slow disk (250 MB/s): S_ logs, SG_ generations
for pol in ('whole', 'bundles4'):
    d0, st0 = load(f'{L}/S_{pol}_j0_s1.json'), load(f'{L}/S_{pol}_j0_s1_steps.json')
    if d0 is None: continue
    for s in (1, 2):
        d1, st1 = load(f'{L}/S_{pol}_j0.4_s{s}.json'), load(f'{L}/S_{pol}_j0.4_s{s}_steps.json')
        if d1 is None: continue
        tot = diff = 0
        for a_, b_ in zip(d0, d1):
            for la, lb in zip(a_, b_):
                a = dict(map(tuple, la)); b = dict(map(tuple, lb))
                for e in set(a) | set(b):
                    tot += 1; diff += a.get(e, 0) != b.get(e, 0)
        n = min(len(st0), len(st1)); dlp = [abs(st0[i][0] - st1[i][0]) for i in range(n)]
        row = {'seed': s, 'decisions_changed': diff / tot, 'steps_dlogprob_gt_0.1': sum(x > 0.1 for x in dlp) / n}
        g0, g1 = load(f'{L}/SG_{pol}_j0_s1.json'), load(f'{L}/SG_{pol}_j0.4_s{s}.json')
        if g0 and g1:
            row['identical_sequences'] = f'{sum(a == b for a, b in zip(g0, g1))}/{len(g0)}'
            row['token_agreement'] = sum(x == y for a, b in zip(g0, g1) for x, y in zip(a, b)) / sum(len(a) for a in g0)
        out.setdefault('slow_' + pol, []).append(row)
print(json.dumps(out, indent=1))
