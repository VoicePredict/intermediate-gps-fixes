"""Verify saved measurements and rebuild the resource tables; no new timings."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
def read(name):return pd.read_csv(HERE/'data'/name,float_precision='round_trip')


def main():
    for line in (HERE/'DATA_SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ',1);assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==h,name
    out=HERE/'outputs';out.mkdir(exist_ok=True)
    t=read('timings.csv.gz');s=read('storage.csv.gz');ing=read('ingestion.csv.gz')
    assert len(t)==43584 and len(ing)==21792 and len(s)==7264
    k=['family','stage','user_id','case_id','arm']
    assert t.groupby(k).size().eq(3).all() and len(t[k+['repeat']].drop_duplicates())==len(t)
    assert t.groupby(['family','stage','arm']).size().eq(908*3).all()
    assert t.user_id.nunique()==36 and t.case_id.nunique()==908
    assert (t.total_wall_ns==t.prepare_wall_ns+t.predict_wall_ns).all()
    assert (t.total_cpu_ns==t.prepare_cpu_ns+t.predict_cpu_ns).all()
    for col in [c for c in t if c.endswith('_ns')]:assert t[col].gt(0).all()
    assert s[s.arm.eq('first_last')].serialized_bytes.eq(48).all()
    assert (s.buffer_payload_bytes==s.stored_points*24).all()
    assert (s.serialized_bytes==s.buffer_payload_bytes).all()
    cols=[c for c in t if c.endswith('_ns')]
    per=t.groupby(k,as_index=False)[cols].median()
    summary=[];paired=[]
    for (family,stage,arm),g in per.groupby(['family','stage','arm']):
        r=dict(family=family,stage=stage,arm=arm,queries=len(g),users=g.user_id.nunique())
        for c in cols:
            r[c[:-3]+'_ms_median']=g[c].median()/1e6;r[c[:-3]+'_ms_p95']=g[c].quantile(.95)/1e6
        r['mean_user_median_total_wall_ms']=g.groupby('user_id').total_wall_ns.median().mean()/1e6
        summary.append(r)
    for (family,stage),g in per.groupby(['family','stage']):
        p=g.pivot(index=['user_id','case_id'],columns='arm',values='total_wall_ns');assert len(p)==908 and p.notna().all().all()
        paired.append(dict(family=family,stage=stage,queries=len(p),median_paired_speedup=(p.full/p.first_last).median(),
            median_paired_saved_ms=(p.full-p.first_last).median()/1e6,two_fix_faster_fraction=float((p.first_last<p.full).mean())))
    summary=pd.DataFrame(summary);summary.to_csv(out/'latency_summary.csv',index=False)
    pd.DataFrame(paired).to_csv(out/'paired_latency.csv',index=False)
    storage=[]
    for (stage,arm),g in s.groupby(['stage','arm']):
        r=dict(stage=stage,arm=arm,queries=len(g))
        for c in ['raw_points','stored_points','buffer_payload_bytes','buffer_bytearray_heap_bytes','gru_input_points','gru_input_bytes','retrieval_input_bytes']:
            for name,v in [('median',g[c].median()),('p95',g[c].quantile(.95)),('max',g[c].max())]:r[c+'_'+name]=v
        storage.append(r)
    storage=pd.DataFrame(storage);storage.to_csv(out/'query_storage_summary.csv',index=False)
    ime=ing.groupby(['stage','arm','user_id','case_id'],as_index=False)[['wall_ns','cpu_ns']].median()
    ist=[]
    for (stage,arm),g in ime.groupby(['stage','arm']):
        ist.append(dict(stage=stage,arm=arm,cumulative_update_wall_ms_median=g.wall_ns.median()/1e6,
            cumulative_update_wall_ms_p95=g.wall_ns.quantile(.95)/1e6,cumulative_update_cpu_ms_median=g.cpu_ns.median()/1e6))
    pd.DataFrame(ist).to_csv(out/'ingestion_summary.csv',index=False)
    mem=read('memory.csv');assert len(mem)==16 and mem.queries.eq(908).all()
    assert (mem.proc_vm_hwm_bytes>=mem.inference_sampled_peak_rss_bytes).all()
    # Accuracy averages users (and five GRU fits); time is per query, one fit.
    acc=read('accuracy_context.csv').set_index(['contrast','stage'],verify_integrity=True)
    assert len(acc)==8 and acc.metric.eq('hit_r90_all').all() and acc.protocol.eq('fixed_minutes').all()
    lines=[r'\begin{tabular}{@{}rrrr@{}}',r'\toprule',
           r'Min & Gain [95\% CI] (pp) & Full & Ends\\']
    for family,key,label in [('retrieval','retrieval','Retrieval'),('gru','uni','GRU')]:
        lines += [r'\midrule',r'\multicolumn{4}{@{}l}{\textit{'+label+r'}}\\']
        for stage in [5,10,20,40]:
            a=acc.loc[(key+'_full_minus_first_last',stage)]
            g=summary[summary.stage.eq(stage) & summary.family.eq(family)].set_index('arm')
            v=g.loc[['full','first_last'],'total_wall_ms_median']
            gain=f'${a.estimate_pp:.2f}$ [${a.ci_low_pp:.2f}$, ${a.ci_high_pp:.2f}$]'
            lines.append(f'{stage} & {gain} & {v.full:.2f} & {v.first_last:.2f}'+r'\\')
    (out/'resource_table.tex').write_text('\n'.join(lines+[r'\bottomrule',r'\end{tabular}'])+'\n')
    # Appendix reports distributions, not four copies of the whole timing table.
    lines=[r'\begin{tabular}{lrrrr}',r'\toprule',r'Measure & 5 min & 10 min & 20 min & 40 min\\',r'\midrule']
    for f,label in [('retrieval','Retrieval P95 (ms)'),('gru','GRU P95 (ms)')]:
        vals=[]
        for stage in [5,10,20,40]:
            g=summary[(summary.family==f)&(summary.stage==stage)].set_index('arm')
            vals.append(f"{g.loc['full','total_wall_ms_p95']:.2f}/{g.loc['first_last','total_wall_ms_p95']:.2f}")
        lines.append(label+' & '+' & '.join(vals)+r'\\')
    g=storage[storage.arm.eq('full')].set_index('stage')
    lines.append(r'Full raw buffer: median (bytes) & '+' & '.join(f'{g.loc[s,"buffer_payload_bytes_median"]:,.0f}' for s in [5,10,20,40])+r'\\')
    lines.append(r'Full raw buffer: P95 (bytes) & '+' & '.join(f'{g.loc[s,"buffer_payload_bytes_p95"]:,.0f}' for s in [5,10,20,40])+r'\\')
    for f,label in [('retrieval','Retrieval RSS peak (MiB)'),('gru','GRU RSS peak (MiB)')]:
        vals=[]
        for stage in [5,10,20,40]:
            g=mem[(mem.family==f)&(mem.stage==stage)].set_index('arm')
            vals.append(f"{g.loc['full','inference_sampled_peak_rss_bytes']/2**20:.1f}/{g.loc['first_last','inference_sampled_peak_rss_bytes']/2**20:.1f}")
        lines.append(label+' & '+' & '.join(vals)+r'\\')
    (out/'resource_detail_table.tex').write_text('\n'.join(lines+[r'\bottomrule',r'\end{tabular}'])+'\n')
    report=dict(status='passed',timed_calls=len(t),buffer_replays=len(ing),cases=908,users=36,
        measured_repeats=3,paired_cases=True,checksums=True,scope='Reaggregation of saved measurements, not remeasurement of hardware or training')
    (out/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
