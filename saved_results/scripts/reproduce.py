"""Replay scored predictions, paired intervals and post-hoc diagnostics. No training."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = ['hit_r90_all', 'within_200m', 'within_1000m']
PAIRS = [('full', 'last'), ('first_last', 'last'), ('full', 'first_last')]


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def macro(values, users):
    return np.mean([values[users == u].mean(axis=0) for u in np.unique(users)], axis=0)


def paired_weights(plan):
    """Equivalent count representation of the ORIGINAL hierarchical resample IDs.

    Repeated draws of a user retain their distinct within-user draws. A single
    weight row applies jointly to all methods, seeds-averaged scores and stages.
    """
    ud = plan['user_draw_positions']
    offsets = plan['within_user_draw_offsets']
    wd = plan['within_user_draw_positions']
    counts = plan['trajectories_per_user']
    starts = np.r_[0, np.cumsum(counts)]
    weights = np.zeros((len(ud), int(starts[-1])))
    for b in range(len(ud)):
        for slot, u in enumerate(ud[b]):
            i = b * ud.shape[1] + slot
            ids = wd[offsets[i]:offsets[i+1]]
            assert len(ids) == counts[u]
            weights[b, starts[u]:starts[u+1]] += np.bincount(
                ids, minlength=int(counts[u])) / (len(ids) * ud.shape[1])
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-14, rtol=0)
    return weights


def pivot_scores(scores):
    # Average correctness across runs; this is NOT a prediction ensemble.
    avg = scores.groupby(['user_id', 'case_id', 'method', 'stage'])[METRICS].mean()
    return avg.reset_index().pivot(index=['user_id', 'case_id'],
                                  columns=['method', 'stage'], values=METRICS).sort_index(axis=1)


def contrast_vector(columns, name, stage):
    metric, name = name
    if name.endswith('_gain_minus_retrieval_gain'):
        model = name.split('_')[0]
        return (contrast_vector(columns, (metric, model+'_full_minus_last'), stage)
                - contrast_vector(columns, (metric, 'retrieval_full_minus_last'), stage))
    model, rest = name.split('_', 1)
    a, b = rest.split('_minus_')
    stages = sorted({c[2] for c in columns})
    vectors = []
    for s in stages:
        v = np.zeros(len(columns))
        v[columns.index((metric, model+'_'+a, s))] = 100
        v[columns.index((metric, model+'_'+b, s))] = -100
        vectors.append(v)
    if stage == 'last_minus_first':
        return vectors[-1] - vectors[0]
    if stage == 'mean_four_stages':
        return np.mean(vectors, axis=0)
    return vectors[stages.index(float(stage))]


def verify():
    lines = (ROOT/'SHA256SUMS').read_text().splitlines()
    for line in lines:
        digest, name = line.split('  ', 1)
        p = ROOT/name
        assert p.is_relative_to(ROOT) and p.is_file(), name
        assert hashlib.sha256(p.read_bytes()).hexdigest() == digest, name
    print(f'PASS: {len(lines)} package checksums', flush=True)


def summarize(values):
    values = np.asarray(values, float)
    loo = (values.sum()-values)/(len(values)-1)
    return dict(users=len(values), estimate_pp=values.mean(),
                positive=int((values > 1e-10).sum()), negative=int((values < -1e-10).sum()),
                tied=int((np.abs(values) <= 1e-10).sum()),
                median_pp=np.median(values), q25_pp=np.quantile(values,.25),
                q75_pp=np.quantile(values,.75), min_pp=values.min(), max_pp=values.max(),
                loo_min_pp=loo.min(), loo_max_pp=loo.max())


def robustness(scores, out):
    user_rows, summaries, seed_rows, stability = [], [], [], []
    for (protocol, model), g in scores.groupby(['protocol', 'model']):
        for metric in METRICS:
            # First seed-average each case, then trajectory-average within users.
            uc = g.groupby(['user_id','case_id','stage','arm'])[metric].mean()
            u = uc.groupby(['user_id','stage','arm']).mean().unstack('arm')
            sc = g.groupby(['seed','user_id','stage','arm'])[metric].mean().unstack('arm')
            for a,b in PAIRS:
                contrast = a+'_minus_'+b
                d = (100*(u[a]-u[b])).unstack('stage')
                sd = (100*(sc[a]-sc[b])).unstack('stage')
                for table in (d,sd):
                    table['last_minus_first'] = table.iloc[:,-1]-table.iloc[:,0]
                    table['mean_four_stages'] = table.iloc[:,:4].mean(axis=1)
                for stage in d.columns:
                    meta = dict(protocol=protocol,model=model,metric=metric,contrast=contrast,stage=stage)
                    summaries.append(dict(**meta,**summarize(d[stage])))
                    user_rows.extend(dict(**meta,user_id=int(uid),difference_pp=float(v))
                                     for uid,v in d[stage].items())
                    sm = sd[stage].groupby('seed').mean()
                    seed_rows.extend(dict(**meta,seed=int(s),estimate_pp=float(v)) for s,v in sm.items())
                    # Retrieval has no stochastic fitting; its seed=0 is a placeholder.
                    if model != 'retrieval':
                        per_user = sd[stage].unstack('seed')
                        stability.append(dict(**meta,seeds=len(sm),min_seed_pp=sm.min(),max_seed_pp=sm.max(),
                            mean_seed_pp=sm.mean(),sd_seed_pp=sm.std(ddof=1),
                            leave_one_seed_out_min_pp=((sm.sum()-sm)/(len(sm)-1)).min(),
                            leave_one_seed_out_max_pp=((sm.sum()-sm)/(len(sm)-1)).max(),
                            positive_seeds=int((sm>1e-10).sum()),negative_seeds=int((sm < -1e-10).sum()),
                            users_positive_all_seeds=int((per_user>1e-10).all(axis=1).sum()),
                            users_negative_all_seeds=int((per_user < -1e-10).all(axis=1).sum())))
    for name,rows in [('user_contrasts',user_rows),('user_robustness',summaries),
                      ('seed_contrasts',seed_rows),('seed_robustness',stability)]:
        pd.DataFrame(rows).to_csv(out/f'{name}.csv', index=False)


def training_diagnostics(out):
    histories = read(ROOT/'data/training_history.csv')
    rows=[]
    for key,g in histories.groupby(['protocol','model','seed','arm']):
        g=g.sort_values('epoch'); loss=g.loss.to_numpy()
        assert g.epoch.tolist()==list(range(1,31)) and np.isfinite(loss).all()
        rows.append(dict(zip(['protocol','model','seed','arm'],key),
            first_loss=loss[0],final_loss=loss[-1],min_loss=loss.min(),
            min_epoch=int(loss.argmin()+1),mean_epochs_16_20=loss[15:20].mean(),
            mean_epochs_26_30=loss[25:30].mean(),
            relative_drop_20_to_30_pct=100*(loss[15:20].mean()-loss[25:30].mean())/loss[15:20].mean(),
            last5_slope=np.polyfit(np.arange(5),loss[-5:],1)[0]))
    assert len(rows)==60
    pd.DataFrame(rows).to_csv(out/'training_diagnostics.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(8,6),sharex=True)
    for row,protocol in enumerate(['point_fraction','fixed_minutes']):
        for col,model in enumerate(['uni','bi']):
            ax=axes[row,col]
            for arm,color in [('full','#1e5675'),('first_last','#a44b12'),('last','#666666')]:
                g=histories[(histories.protocol==protocol)&(histories.model==model)&(histories.arm==arm)]
                loss=g.pivot(index='epoch',columns='seed',values='loss')
                ax.plot(loss.index,loss.mean(axis=1),label=arm,color=color,lw=1.3)
                ax.fill_between(loss.index,loss.min(axis=1),loss.max(axis=1),color=color,alpha=.16)
            ax.set_title(('Point fractions' if row==0 else 'Fixed minutes')+' / '+('GRU' if col==0 else 'BiGRU'))
            ax.set_xlabel('Epoch');ax.set_ylabel('Logged training loss')
            ax.spines[['top','right']].set_visible(False)
            ax.grid(alpha=.15)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.suptitle('Training-mode batch loss: mean and range over five seeds',fontsize=11)
    fig.tight_layout(rect=(0,.06,1,.96))
    fig.savefig(out/'training_curves.png',dpi=180)
    fig.savefig(out/'training_curves.pdf',metadata={'Creator':'','Producer':'','CreationDate':None})
    plt.close(fig)


def figure_rows(contrasts):
    """Keep the original paired intervals; do not subtract marginal intervals."""
    import pandas as pd

    panels = []
    for protocol, stages in [('point_fraction', ['0.25', '0.5', '0.66', '0.75']),
                             ('fixed_minutes', ['5', '10', '20', '40'])]:
        for comparison in ('full_minus_first_last', 'first_last_minus_last'):
            for model in ('retrieval', 'uni', 'bi'):
                selected = contrasts.loc[
                    (contrasts.protocol == protocol) & (contrasts.metric == 'hit_r90_all')
                    & (contrasts.contrast == model + '_' + comparison)
                ].set_index('stage', verify_integrity=True).loc[stages]
                panels.append(selected.reset_index())
    return pd.concat(panels, ignore_index=True)


def draw_figure(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(6.15, 4.35), sharex=True)
    columns = [('Point fractions', ['25%', '50%', '66%', '75%']),
               ('Fixed minutes', ['5 min', '10 min', '20 min', '40 min'])]
    methods = [('Retrieval', '#1e5675', 'o', .20), ('GRU', '#a44b12', 's', 0),
               ('BiGRU', '#555555', '^', -.20)]
    groups = iter(rows.groupby(['protocol', 'contrast'], sort=False))
    for col, (title, labels) in enumerate(columns):
        for row, comparison in enumerate(('Full prefix − Two fixes', 'Two fixes − Latest fix')):
            ax = axes[row, col]
            y = np.arange(4)[::-1]
            for method, color, marker, offset in methods:
                _, data = next(groups)
                v, lo, hi = data[['estimate_pp', 'ci_low_pp', 'ci_high_pp']].to_numpy(float).T
                assert len(v) == 4 and np.all(lo > -11) and np.all(hi < 15)
                ax.errorbar(v, y + offset, xerr=[v - lo, hi - v], fmt=marker, color=color,
                            ms=3.1, capsize=1.8, lw=.9, label=method)
            ax.axvline(0, color='.4', lw=.8, ls='--')
            ax.set_yticks(y, labels)
            ax.set_ylim(-.5, 3.5)
            ax.set_xlim(-11, 15)
            ax.set_xticks([-10, -5, 0, 5, 10, 15])
            ax.tick_params(axis='x', labelbottom=True)
            heading = f'({"abcd"[2*row+col]}) {comparison}'
            ax.set_title(f'{title}\n{heading}' if row == 0 else heading, fontsize=8.5, pad=6)
            ax.grid(axis='x', color='.9', lw=.6)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.tick_params(axis='y', length=0)
            if row:
                ax.set_xlabel('Hit@R90 difference (pp)')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center',
               ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(w_pad=1.3, h_pad=1.1, rect=(0, .06, 1, 1))
    fig.savefig(output.with_suffix('.pdf'), metadata={'Creator': '', 'Producer': '', 'CreationDate': None})
    fig.savefig(output.with_suffix('.png'), dpi=220)
    plt.close(fig)


def assets(rates, contrasts, out, *, frozen=True):
    rows = figure_rows(contrasts)
    draw_figure(rows, out / 'figure1')
    rows.to_csv(out / 'figure1_values.csv', index=False)
    lines=[r'\begin{tabular}{llrrr}',r'\toprule',r'Method & Stage & Full & Ends & Last\\',r'\midrule']
    for protocol,stages in [('point_fraction',[.25,.75]),('fixed_minutes',[5,40])]:
        if protocol=='fixed_minutes':lines.append(r'\midrule')
        for model,label in [('retrieval','Retrieval'),('uni','GRU'),('bi','BiGRU')]:
            for index,stage in enumerate(stages):
                vals=[]
                for arm in ['full','first_last','last']:
                    r=rates[(rates.protocol==protocol)&(rates.metric=='hit_r90_all')&(rates.contrast==model+'_'+arm)&(rates.stage==stage)]
                    assert len(r)==1;vals.append(float(r.iloc[0].estimate_pp))
                sl=f'{int(stage*100)}\\%' if protocol=='point_fraction' else f'{int(stage)} min'
                lines.append(f'{label if index==0 else ""} & {sl} & '+' & '.join(f'{v:.2f}' for v in vals)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    text='\n'.join(lines)+'\n'
    if frozen:
        assert text==(ROOT/'reference/table1.tex').read_text(), 'Table 1 mismatch'
    (out/'table1.tex').write_text(text)


def reproduce():
    verify()
    out=ROOT/'outputs';out.mkdir(exist_ok=True)
    scores=read(ROOT/'data/case_scores.csv.gz')
    assert set(scores.columns)=={'protocol','model','arm','method','seed','stage','user_id','case_id',*METRICS}
    assert not scores.duplicated(['protocol','method','seed','stage','user_id','case_id']).any()
    assert scores[METRICS].isin([0,1]).all().all()
    reference=read(ROOT/'reference/contrasts.csv'); rate_ref=read(ROOT/'reference/rates.csv')
    rows=[]; rate_rows=[]; errors=[]
    for protocol,g in scores.groupby('protocol'):
        expected_cases,expected_users=(1475,37) if protocol=='point_fraction' else (908,36)
        assert g[['user_id','case_id']].drop_duplicates().shape[0]==expected_cases
        assert g.user_id.nunique()==expected_users
        assert g.groupby(['method','seed']).size().eq(expected_cases*4).all()
        assert g[g.model!='retrieval'].groupby(['method','user_id','case_id','stage']).seed.nunique().eq(5).all()
        pivot=pivot_scores(g)
        order=read(ROOT/f'data/{protocol}_case_index.csv')
        pivot=pivot.reindex(pd.MultiIndex.from_frame(order[['user_id','case_id']]))
        assert not pivot.isna().any().any()
        plan=dict(np.load(ROOT/f'data/{protocol}_plan.npz'))
        assert order.groupby('user_position',sort=True).size().tolist()==plan['trajectories_per_user'].tolist()
        assert order.groupby('user_position',sort=True).user_id.first().tolist()==plan['users'].tolist()
        assert order.user_position.tolist()==np.repeat(np.arange(expected_users),plan['trajectories_per_user']).tolist()
        for _,og in order.groupby('user_position'):
            assert og.within_user_position.tolist()==list(range(len(og)))
        cols=list(pivot.columns); matrix=pivot.to_numpy(float)
        observed=macro(matrix,order.user_id.to_numpy())
        draws=paired_weights(plan)@matrix
        stored=np.load(ROOT/f'reference/{protocol}_draws.npz')
        stored_cols=[tuple(x) for x in json.loads((ROOT/f'reference/{protocol}_columns.json').read_text())]
        assert cols==stored_cols
        np.testing.assert_allclose(observed,stored['observed'],atol=2e-12,rtol=0)
        np.testing.assert_allclose(draws,stored['draws'],atol=2e-12,rtol=0)
        errors.append(float(np.max(np.abs(draws-stored['draws']))))
        for r in reference[reference.protocol==protocol].itertuples():
            v=contrast_vector(cols,(r.metric,r.contrast),r.stage)
            val=[observed@v,*np.quantile(draws@v,[.025,.975])]
            np.testing.assert_allclose(val,[r.estimate_pp,r.ci_low_pp,r.ci_high_pp],atol=1e-9,rtol=0)
            rows.append(dict(protocol=protocol,metric=r.metric,contrast=r.contrast,stage=str(r.stage),estimate_pp=val[0],ci_low_pp=val[1],ci_high_pp=val[2]))
        for r in rate_ref[rate_ref.protocol==protocol].itertuples():
            i=cols.index((r.metric,r.contrast,r.stage))
            val=[100*observed[i],*np.quantile(100*draws[:,i],[.025,.975])]
            np.testing.assert_allclose(val,[r.estimate_pp,r.ci_low_pp,r.ci_high_pp],atol=1e-9,rtol=0)
            rate_rows.append(dict(protocol=protocol,metric=r.metric,contrast=r.contrast,stage=r.stage,estimate_pp=val[0],ci_low_pp=val[1],ci_high_pp=val[2]))
        print(f'PASS: {protocol}, {expected_cases} cases, {expected_users} users, 10000 original paired draws',flush=True)
    rates=pd.DataFrame(rate_rows);contrasts=pd.DataFrame(rows)
    rates.to_csv(out/'rates.csv',index=False);contrasts.to_csv(out/'contrasts.csv',index=False)
    robustness(scores,out);training_diagnostics(out);assets(rates,contrasts,out)
    report=dict(status='passed',contrasts=len(rows),rates=len(rate_rows),maximum_draw_absolute_error=max(errors),
                table1_byte_identical=True,new_training=False)
    (out/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['verify','results'])
    args=parser.parse_args()
    verify() if args.command=='verify' else reproduce()
