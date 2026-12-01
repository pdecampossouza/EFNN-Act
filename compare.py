"""Three paired seeds, fixed thresholds, and label-count-matched random reference."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from demo import stream,run

def main():
    p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,nargs='+',default=[42,0,1]); p.add_argument('--thresholds',type=float,nargs='+',default=[1e-6,.001,.003,.008,.02]); p.add_argument('--output',default='example_output'); a=p.parse_args(); out=Path(a.output); out.mkdir(exist_ok=True,parents=True); rows=[]
    for seed in a.seeds:
        X,y,_=stream(seed); _,_,s,_,_=run(X,y,180,.003,seed,policy='full'); rows.append(s)
        for th in a.thresholds:
            _,_,s,_,_=run(X,y,180,th,seed); rows.append(s)
            rng=np.random.default_rng(seed+99); mask=np.zeros(s['samples'],bool); mask[rng.choice(len(mask),s['labels'],replace=False)]=True
            _,_,r,_,_=run(X,y,180,th,seed,policy='random',mask=mask); rows.append(r)
    with (out/'comparison.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    summary=[]
    for th in a.thresholds:
        g={mode:[r for r in rows if r['policy']==mode and (mode=='full' or r['theta']==th)] for mode in ('active','random','full')}; entry={'theta':th}
        for mode,rs in g.items():
            entry[mode+'_accuracy']=float(np.mean([r['accuracy'] for r in rs])); entry[mode+'_std']=float(np.std([r['accuracy'] for r in rs],ddof=1)) if len(rs)>1 else 0.; entry[mode+'_rate']=float(np.mean([r['rate'] for r in rs]))
        summary.append(entry)
    (out/'comparison_summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.7)); colors={'active':'#007f83','random':'#ca8642','full':'#395c9b'}
    for mode in ('active','random'):
        x=np.array([s[mode+'_rate']*100 for s in summary]); y=np.array([s[mode+'_accuracy']*100 for s in summary]); e=np.array([s[mode+'_std']*100 for s in summary]); idx=np.argsort(x); ax.errorbar(x[idx],y[idx],yerr=e[idx],marker='o',label=mode.capitalize(),capsize=3,color=colors[mode]);
    ax.axhline(summary[0]['full_accuracy']*100,color=colors['full'],ls='--',label='Full supervision (100% labels)'); ax.set(xlabel='Online labels requested (%)',ylabel='Prequential accuracy (%)',title='Label efficiency | mean +/- sample SD across paired seeds'); ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(out/'label_efficiency.png',dpi=180); plt.close(fig)
if __name__=='__main__': main()
