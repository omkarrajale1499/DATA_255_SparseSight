"""Motion split (experiment E10, post hoc; section 7 of the report).

Splits the test questions into thirds by mean token novelty over frame groups 1-7 and
compares temporal patch with random and uniform selection inside each third.

    python scripts/motion_split.py results/05_test_final_a100/predictions_shard0of1.jsonl.gz results/motion_split.csv
"""
import pandas as pd, numpy as np, sys, json
df = pd.read_json(sys.argv[1], lines=True, dtype={'video_id': str, 'question_id': str})
df['qid'] = df.video_id + '/' + df.question_id
gs = df[df.condition == 'temporal_frame_none_0.1'].set_index('qid').group_scores
motion = gs.map(lambda g: float(np.mean(g[1:])))
W = df.pivot_table(index=['qid', 'video_id'], columns='condition', values='exact_match').reset_index()
for r in ('0.5', '0.25', '0.1'):
    W[f'random_mean_{r}'] = W[[f'random_{r}_seed{s}' for s in (17, 42, 255)]].mean(1)
W['motion'] = W.qid.map(motion)
W['tercile'] = pd.qcut(W.motion, 3, labels=['low', 'mid', 'high'])
rng = np.random.default_rng(0); B = 2000
def boot(sub, d):
    v, i = np.unique(sub.video_id.values, return_inverse=True)
    s = np.bincount(i, weights=d); n = np.bincount(i)
    dr = rng.integers(0, len(v), (B, len(v))); est = s[dr].sum(1) / n[dr].sum(1)
    return d.mean(), np.percentile(est, 2.5), np.percentile(est, 97.5), est
rows = []
print('motion score quantiles:', W.motion.quantile([0, 1/3, 2/3, 1]).round(4).tolist())
print('videos per tercile:', W.groupby('tercile', observed=True).video_id.nunique().to_dict())
for r in ('0.5', '0.25', '0.1'):
    for comp in ('random_mean', 'uniform'):
        for t in ('low', 'mid', 'high'):
            sub = W[W.tercile == t]; d = (sub[f'temporal_patch_{r}'] - sub[f'{comp}_{r}']).values
            m, lo, hi, _ = boot(sub, d)
            rows.append(dict(keep=r, contrast=f'patch - {comp}', tercile=t, n=len(sub), diff=m, lo=lo, hi=hi,
                             unpruned_em=sub.unpruned.mean(), patch_em=sub[f'temporal_patch_{r}'].mean(), comp_em=sub[f'{comp}_{r}'].mean()))
R = pd.DataFrame(rows)
pd.set_option('display.width', 200)
print(R.round(3).to_string(index=False))
# interaction: (high - low) difference of differences, bootstrapping videos jointly
print('\n-- interaction: effect in HIGH minus effect in LOW tercile --')
vids = np.unique(W.video_id.values); vidx = {v: k for k, v in enumerate(vids)}
W['vi'] = W.video_id.map(vidx)
for r in ('0.5', '0.25', '0.1'):
    for comp in ('random_mean', 'uniform'):
        d = (W[f'temporal_patch_{r}'] - W[f'{comp}_{r}']).values
        hiM, loM = (W.tercile == 'high').values, (W.tercile == 'low').values
        sh = np.bincount(W.vi[hiM], weights=d[hiM], minlength=len(vids)); nh = np.bincount(W.vi[hiM], minlength=len(vids))
        sl = np.bincount(W.vi[loM], weights=d[loM], minlength=len(vids)); nl = np.bincount(W.vi[loM], minlength=len(vids))
        dr = rng.integers(0, len(vids), (B, len(vids)))
        est = sh[dr].sum(1) / nh[dr].sum(1) - sl[dr].sum(1) / nl[dr].sum(1)
        pt = d[hiM].mean() - d[loM].mean()
        print(f'keep {r:4s} patch - {comp:11s}: high - low = {pt:+.3f} [{np.percentile(est, 2.5):+.3f}, {np.percentile(est, 97.5):+.3f}]')
# how mixed are videos across terciles? (several questions per video at different times)
mix = W.groupby('video_id').tercile.nunique()
print('\nvideos whose questions fall in >1 tercile:', int((mix > 1).sum()), 'of', len(mix))
R.to_csv(sys.argv[2], index=False)
