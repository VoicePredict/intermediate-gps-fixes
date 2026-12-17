"""Regenerate supplementary tables from frozen, author-anonymous aggregate CSVs."""
import csv
import hashlib
from pathlib import Path

HERE=Path(__file__).resolve().parent


def rows(name):
    with (HERE/'data'/name).open(newline='') as f:return list(csv.DictReader(f))


def interval(row):
    values=[float(row[k]) for k in ['estimate_pp','ci_low_pp','ci_high_pp']]
    return '$'+f'{values[0]:.2f}\;[{values[1]:.2f},\,{values[2]:.2f}]'+'$'


def table(protocol,budget_change):
    source=rows('contrasts.csv');selected={}
    for r in source:
        if r['protocol']==protocol and r['metric']=='hit_r90_all':
            selected[(r['direction'],r['contrast'],r['stage'])]=r
    stages=['0.25','0.5','0.66','0.75'] if protocol=='point_fraction' else ['5.0','10.0','20.0','40.0']
    prefix='budget_change_' if budget_change else 'e60_'
    labels=['25\%','50\%','66\%','75\%'] if protocol=='point_fraction' else ['5 min','10 min','20 min','40 min']
    stages+=['mean_four_stages','last_minus_first'];labels+=['Mean','Stage change']
    lines=[r'\begin{tabular}{llrrr}',r'\toprule',r'Model & Stage & Full $-$ last & Ends $-$ last & Full $-$ ends\\',r'\midrule']
    for d,model in [('uni','GRU'),('bi','BiGRU')]:
        if d=='bi':lines.append(r'\midrule')
        for i,(stage,label) in enumerate(zip(stages,labels)):
            vals=[interval(selected[(d,prefix+c,stage)]) for c in ['full_minus_last','first_last_minus_last','full_minus_first_last']]
            lines.append(f'{model if i==0 else ""} & {label} & '+' & '.join(vals)+r' \\')
    return '\n'.join(lines+[r'\bottomrule',r'\end{tabular}'])+'\n'


def main():
    for line in (HERE/'DATA_SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ',1)
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==h,name
    for protocol in ['point_fraction','fixed_minutes']:
        for change in [False,True]:
            (HERE/f'{protocol}_{"change" if change else "60"}.tex').write_text(table(protocol,change))
    scores=rows('selection_scores.csv')
    lines=[r'\begin{tabular}{rr}',r'\toprule',r'Epochs & Discovery-validation Hit@R90 (\%)\\',r'\midrule']
    for r in scores:lines.append(f'{int(r["epoch"])} & {100*float(r["score"]):.3f}'+r' \\')
    (HERE/'selection.tex').write_text('\n'.join(lines+[r'\bottomrule',r'\end{tabular}'])+'\n')
    grid=sorted(rows('grid_weight_selection.csv'),key=lambda r:float(r['alpha']))
    assert len(grid)==8
    assert float(max(grid,key=lambda r:float(r['mean_user_macro_hit_r90']))['alpha'])==1/32
    labels={0.0:'0',1/64:r'$1/64$',1/32:r'$1/32$ (selected)',1.0:'1'}
    lines=[r'\begin{tabular}{lr}',r'\toprule',r'Last-state weight $\alpha$ & Discovery-validation Hit@R90 (\%)\\',r'\midrule']
    for r in grid:
        a=float(r['alpha'])
        lines.append(f'{labels.get(a,str(a))} & {100*float(r["mean_user_macro_hit_r90"]):.3f}'+r' \\')
    (HERE/'grid_weight_selection.tex').write_text('\n'.join(lines+[r'\bottomrule',r'\end{tabular}'])+'\n')
    print('Supplementary tables regenerated; data checksums passed.')


if __name__=='__main__':main()
