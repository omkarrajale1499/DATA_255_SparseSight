"""Recompute the headline statistics from the saved test predictions.

Covers integrity checks, an independent exact-match re-score, H1, Ablation 2, per-seed and ANLS
contrasts, retention, subgroups, and the within-method H2 check.

    python scripts/check_results.py results/05_test_final_a100/predictions_shard0of1.jsonl.gz
"""
import pandas as pd, numpy as np, json, sys, re, unicodedata, math
from collections import Counter
P = sys.argv[1]
df = pd.read_json(P, lines=True, dtype={'video_id': str, 'question_id': str})
df['qid'] = df.video_id + '/' + df.question_id
out = []
def say(*a): print(*a); 

# ---------- 1. integrity ----------
say('rows', len(df), '| questions', df.qid.nunique(), '| videos', df.video_id.nunique(), '| conditions', df.condition.nunique())
say('duplicate (q,cond):', int(df.duplicated(['qid', 'condition']).sum()))
cov = df.groupby('condition').qid.nunique(); say('every condition covers all questions:', bool((cov == df.qid.nunique()).all()))
say('GPUs:', df.gpu.unique().tolist())
tok = df.groupby('condition').kept_visual_tokens.agg(['min', 'max']); say('budgets exact per condition:', bool((tok['min'] == tok['max']).all()))
bad_tok = df[df.kept_by_group.map(sum) != df.kept_visual_tokens]; say('kept_by_group sums mismatch:', len(bad_tok))
expected = {1.0: 8064, 0.5: 4032, 0.25: 2016, 0.1: 806}
say('tokens match budget:', bool((df.kept_visual_tokens == df.keep_ratio.map(expected)).all()))
say('empty predictions:', int((df.prediction.fillna('').str.strip() == '').sum()), '| hit token limit:', int(df.hit_token_limit.sum()))
pt = df[df.method == 'temporal'].groupby('condition').kept_by_group.agg(lambda s: Counter(tuple(x) for x in s).most_common(2))
say('temporal per-group quotas (most common):'); [say('  ', k, v) for k, v in pt.items()]
un = df[df.method == 'uniform'].groupby('condition').kept_by_group.agg(lambda s: Counter(tuple(x) for x in s).most_common(1)); say('uniform quotas:', un.to_dict())

# ---------- 2. independent re-score of exact match (my reading of sparsesight_metrics_v2) ----------
ART = {'a', 'an', 'the'}
def norm(s):
    s = unicodedata.normalize('NFKC', str(s or '')).lower()
    s = s.replace("'", '').replace('\u2019', '')
    s = re.sub(r'(?<=\d)[.,:](?=\d)', lambda m: '\0' + m.group(0), s)   # protect punctuation between digits
    s = re.sub(r'[^\w\s\0]|_', ' ', s.replace('\0.', '\x01').replace('\0,', '\x02').replace('\0:', '\x03'))
    s = s.replace('\x01', '.').replace('\x02', ',').replace('\x03', ':')
    return ' '.join(w for w in s.split() if w not in ART)
df['em_mine'] = (df.prediction.map(norm) == df.correct_answer.map(norm)).astype(int)
agree = (df.em_mine == df.exact_match).mean(); say(f'my EM re-score agrees with stored EM on {agree:.4%} of rows')
dis = df[df.em_mine != df.exact_match][['prediction', 'correct_answer', 'exact_match', 'em_mine']].drop_duplicates().head(8)
if len(dis): say(dis.to_string())

# ---------- 3. recompute headline stats ----------
W = df.pivot_table(index=['qid', 'video_id'], columns='condition', values='exact_match').reset_index()
WA = df.pivot_table(index=['qid', 'video_id'], columns='condition', values='anls').reset_index()
rng = np.random.default_rng(0)
vids = W.video_id.values; uv, vidx = np.unique(vids, return_inverse=True)
def cluster_ci(d, B=2000):
    s = np.bincount(vidx, weights=d, minlength=len(uv)); n = np.bincount(vidx, minlength=len(uv))
    draws = rng.integers(0, len(uv), (B, len(uv)))
    est = s[draws].sum(1) / n[draws].sum(1)
    return d.mean(), np.percentile(est, [2.5, 97.5])
def mcnemar(a, b):
    x, y = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum()); n = x + y
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(x, y) + 1)) / 2 ** n) if n else 1.0
    return x, y, p
def cmp(T, a, b, label):
    d = (T[a] - T[b]).values; m, ci = cluster_ci(d); x, y, p = mcnemar(T[a].values, T[b].values) if T is W and 'random_mean' not in a + b else (None, None, None)  # McNemar needs 0/1 scores, not a seed mean
    say(f'{label:48s} {m:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]' + (f'  only-a {x} / only-b {y}  p={p:.2e}' if x is not None else ''))
say('\nEM per condition:'); say(W.drop(columns=['qid', 'video_id']).mean().round(4).to_string())
for r in ('0.5', '0.25', '0.1'):
    W[f'random_mean_{r}'] = W[[f'random_{r}_seed{s}' for s in (17, 42, 255)]].mean(1)
    WA[f'random_mean_{r}'] = WA[[f'random_{r}_seed{s}' for s in (17, 42, 255)]].mean(1)
say('\n-- H1 and ablation (EM) --')
for r in ('0.5', '0.25', '0.1'):
    cmp(W, f'temporal_patch_{r}', f'uniform_{r}', f'patch - uniform @{r}')
    cmp(W, f'temporal_patch_{r}', f'random_mean_{r}', f'patch - random mean @{r}')
    cmp(W, f'temporal_patch_{r}', f'temporal_frame_none_{r}', f'patch - frame_none @{r}')
    cmp(W, f'uniform_{r}', f'random_mean_{r}', f'uniform - random mean @{r}')
say('\n-- H1 with each random seed separately @0.1 --')
for s in (17, 42, 255): cmp(W, 'temporal_patch_0.1', f'random_0.1_seed{s}', f'patch - random seed {s} @0.1')
say('\n-- Same contrasts on ANLS (robustness to the exact-match metric) --')
for r in ('0.5', '0.25', '0.1'):
    cmp(WA, f'temporal_patch_{r}', f'uniform_{r}', f'ANLS patch - uniform @{r}'); cmp(WA, f'temporal_patch_{r}', f'random_mean_{r}', f'ANLS patch - random mean @{r}')

# ---------- 4. retention among questions unpruned gets right ----------
say('\n-- Retention: share of unpruned-correct questions still correct --')
R = W[W.unpruned == 1]; say('n unpruned-correct:', len(R))
for c in ['uniform', 'random_mean', 'temporal_patch', 'temporal_frame_none']:
    say(f'  {c:20s}', '  '.join(f'{r}: {R[f"{c}_{r}"].mean():.3f}' for r in ('0.5', '0.25', '0.1')))
say('  gains (wrong unpruned -> right pruned) @0.1:', {c: int(((W.unpruned == 0) & (W[f'{c}_0.1'] == 1)).sum()) for c in ['uniform', 'temporal_patch', 'temporal_frame_none']})

# ---------- 5. H1 by subgroup ----------
meta = df[df.condition == 'unpruned'][['qid', 'question_type', 'correct_answer']]
meta['alen'] = meta.correct_answer.map(lambda s: len(norm(s).split())).clip(upper=4).map({0: '0', 1: '1', 2: '2', 3: '3', 4: '>3'})
M = W.merge(meta, on='qid')
M['d'] = M['temporal_patch_0.1'] - M['uniform_0.1']; M['dr'] = M['temporal_patch_0.1'] - M['random_mean_0.1']
say('\n-- patch - uniform / patch - random @0.1 by subgroup --')
say(M.groupby('question_type')[['d', 'dr']].mean().join(M.groupby('question_type').size().rename('n')).round(3).to_string())
say(M.groupby('alen')[['d', 'dr']].mean().join(M.groupby('alen').size().rename('n')).round(3).to_string())

# ---------- 6. H2 confound check: completeness within ONE method (random seeds), same question and budget ----------
h = df[df.h2_localized == 1]
say('\nH2 localized questions:', h.qid.nunique())
rows = []
for r in (0.5, 0.25, 0.1):
    sub = h[(h.method == 'random') & (h.keep_ratio == r)]
    for q, g in sub.groupby('qid'):
        g = g.sort_values('completeness')
        if g.completeness.iloc[-1] > g.completeness.iloc[0]:
            rows.append({'qid': q, 'video_id': g.video_id.iloc[0], 'r': r, 'gain': g.exact_match.iloc[-1] - g.exact_match.iloc[0]})
G = pd.DataFrame(rows)
if len(G):
    gv, gi = np.unique(G.video_id, return_inverse=True)
    s = np.bincount(gi, weights=G.gain.values); n = np.bincount(gi)
    dr = rng.integers(0, len(gv), (2000, len(gv))); est = s[dr].sum(1) / n[dr].sum(1)
    say(f'H2 within random selection only (more vs less complete seed, same question+budget): {G.gain.mean():+.3f} '
        f'[{np.percentile(est, 2.5):+.3f}, {np.percentile(est, 97.5):+.3f}], pairs={len(G)}, questions={G.qid.nunique()}')
cm = h.groupby('condition')[['completeness', 'exact_match']].mean().round(3)
say('H2 subset: mean completeness vs EM by condition @0.1:'); say(cm.loc[[c for c in cm.index if c.endswith('0.1')]].to_string())
