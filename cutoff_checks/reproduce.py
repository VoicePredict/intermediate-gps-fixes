"""Recompute the dynamic retrieval analysis and fixed-population input checks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
METRICS = ["hit_r90_all","within_200m","within_1000m"]
PAIRS = [("full","first_last"),("full","last"),("first_last","last")]
STAGES = [5,10,20,40]


def bootstrap(frame, minute, hashes):
    # Rebuild the indices in the original RNG order, then check every array
    # against the frozen plan before evaluating any percentile.
    lengths = frame.groupby(level=0).size().to_numpy(np.uint16)
    rng = np.random.default_rng(np.random.SeedSequence([20261206,minute]))
    n = len(lengths)
    users = rng.integers(0,n,size=(10000,n),dtype=np.uint8)
    sizes = lengths[users].ravel().astype(np.int64)
    offsets = np.r_[0,np.cumsum(sizes)]
    within = np.empty(offsets[-1],dtype=np.uint16)
    for i,k in enumerate(sizes):
        within[offsets[i]:offsets[i+1]]=rng.integers(0,int(k),size=int(k),dtype=np.uint16)
    for key, arr in dict(trajectories_per_user=lengths,user_draw_positions=users,
                         within_user_draw_positions=within,within_user_draw_offsets=offsets).items():
        assert sha256(arr.tobytes()).hexdigest()==hashes[key],key
    # Independent aggregation over a flat matrix of paired binary outcomes.
    matrix = frame.to_numpy(np.int8)
    starts = np.r_[0,np.cumsum(lengths,dtype=np.int64)][users.ravel()]
    draws = np.empty((len(users),matrix.shape[1]))
    for b in range(0,len(users),100):
        a,z = b*n,(b+100)*n
        idx = within[offsets[a]:offsets[z]]+np.repeat(starts[a:z],sizes[a:z])
        counts = np.add.reduceat(matrix[idx],offsets[a:z]-offsets[a],axis=0,dtype=np.int64)
        draws[b:b+100] = (counts/sizes[a:z,None]).reshape(100,n,-1).mean(1)
    return frame.groupby(level=0).mean().mean().to_numpy(),draws


def dynamic(out,base):
    scores = pd.read_csv(DATA/"dynamic.csv.gz")
    order = pd.read_csv(base/"data/point_fraction_case_index.csv")
    assert set(zip(scores.user_id,scores.case_id)) <= set(zip(order.user_id,order.case_id))
    plans = json.loads((DATA/"plan_hashes.json").read_text())
    reference = pd.read_csv(DATA/"reference.csv")
    assert set(scores.minute)==set(STAGES) and scores[METRICS].isin([0,1]).all().all()
    counts = pd.read_csv(DATA/"history_counts.csv").set_index("minute")
    results, adjusted = [], []
    for t in STAGES:
        g=scores[scores.minute==t]
        x=g.pivot(index=["user_id","case_id"],columns="arm",values=METRICS).sort_index()
        assert x.shape[1]==9 and not x.isna().any().any()
        assert g.groupby("user_id").candidate_pool_size.nunique().eq(1).all()
        used=g.groupby("user_id").candidate_pool_size.first().sum()
        # Eligible histories include those of users without a query this minute.
        all_histories=used+counts.loc[t,"not_queried"]
        assert all_histories==counts.loc[t,"eligible"]
        obs,draws=bootstrap(x,t,plans[str(t)])
        for metric in METRICS:
            for a,b in [("full",None),("first_last",None),("last",None)]+PAIRS:
                i=x.columns.get_loc((metric,a))
                v=obs[i];d=draws[:,i];key=a
                if b:
                    j=x.columns.get_loc((metric,b))
                    v=v-obs[j]; d=d-draws[:,j]; key+="_minus_"+b
                lo,hi=np.quantile(100*d,[.025,.975])
                if b:
                    adjusted.append([t,metric,key,*np.quantile(100*d,[.00625,.99375])])
                results.append([t,len(x),g.user_id.nunique(),all_histories,used,metric,key,100*v,lo,hi])
    table=pd.DataFrame(results,columns=reference.columns)
    pd.testing.assert_frame_equal(table,reference,atol=1e-10,rtol=0)
    table.to_csv(out/"dynamic_results.csv",index=False)
    pd.DataFrame(adjusted,columns=["minute","metric","contrast","low9875","high9875"]).to_csv(
        out/"dynamic_intervals.csv",index=False)
    print("Verified 72 dynamic rates/contrasts against 4 frozen plans",flush=True)


def checks(out,base):
    rows=[]
    for protocol,stages in [("point_fraction",[.25,.5,.66,.75]),("fixed_minutes",STAGES)]:
        path=base/"reference"
        cols=[tuple(c) for c in json.loads((path/f"{protocol}_columns.json").read_text())]
        p=np.load(path/f"{protocol}_draws.npz")
        assert len(p["draws"])==10000
        for model in ["retrieval","uni","bi"]:
            for a,b in PAIRS:
                for t in stages:
                    i,j=[cols.index(("hit_r90_all",model+"_"+arm,t)) for arm in (a,b)]
                    d=100*(p["draws"][:,i]-p["draws"][:,j])
                    point=100*(p["observed"][i]-p["observed"][j])
                    rows.append([protocol,model,a+"_minus_"+b,t,point,
                                 *np.quantile(d,[.025,.975,.00625,.99375])])
    table=pd.DataFrame(rows,columns=["protocol","model","contrast","stage","estimate_pp",
                         "low95","high95","low9875","high9875"])
    table.to_csv(out/"four_stage_intervals.csv",index=False)
    s=pd.read_csv(base/"data/case_scores.csv.gz")
    s=s[(s.protocol=="fixed_minutes") & (s.model=="retrieval")].rename(columns={"stage":"minute"})
    idx=["minute","user_id","case_id"]
    x=s.pivot(index=idx,columns="arm",values="hit_r90_all")
    ages=pd.read_csv(DATA/"common_age.csv").set_index(idx)
    assert len(x)==3632 and x.index.equals(ages.sort_index().index) and not x.isna().any().any()
    x=x.join(ages,validate="one_to_one")
    fresh=[]
    for t,g in x.groupby(level=0):
        h=g[g.age_s<=60]
        r=h.groupby(level=1).mean().mean()
        fresh.append([t,g.age_s.median(),g.age_s.quantile(.9),len(h),
                      h.index.get_level_values(1).nunique(),100*(r.full-r.first_last),100*(r.full-r["last"])])
    pd.DataFrame(fresh,columns=["minute","median_age","p90_age","n","users","full_minus_ends","full_minus_last"]).to_csv(out/"freshness.csv",index=False)


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Run with assertions enabled")
    parser=argparse.ArgumentParser()
    parser.add_argument("--base",type=Path,default=HERE.parent/"saved_results")
    args=parser.parse_args()
    out=HERE/"outputs"
    out.mkdir(exist_ok=True)
    checks(out,args.base)
    dynamic(out,args.base)
