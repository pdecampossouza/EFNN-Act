"""Synthetic stream: predict before query, oracle access only on selected rows."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from efnn_act import EFNNAct

NAMES=['Sensor A','Sensor B','Noise']

def stream(seed=42,n=900,warm=180,drift='gradual'):
    if n<=warm+20: raise ValueError('stream too short')
    rng=np.random.default_rng(seed); y=rng.integers(0,2,n); sign=2*y-1
    p=np.linspace(0,1,n); shift=np.clip((p-.45)/.20,0,1) if drift=='gradual' else (p>=.55).astype(float) if drift=='abrupt' else np.zeros(n)
    # Small moving cluster centers; a second informative sensor strengthens.
    a=.50+sign*(.23-.08*shift)+.065*rng.normal(size=n)
    b=.50+sign*(.055+.16*shift)+.075*rng.normal(size=n)+.075*shift
    noise=.50+.12*rng.normal(size=n)
    return np.clip(np.c_[a,b,noise],0,1),y,shift

def run(X,y,warm,theta,seed,policy='active',mask=None,neuron='auto',method='alpha',geometry='shadow',alpha=.5,budget=16,track=False):
    model=EFNNAct(X.shape[1],2,theta=theta,seed=seed,neuron=neuron,specificity_method=method,geometry=geometry,alpha=alpha,domain_width=np.ones(X.shape[1]),max_rules=budget)
    model.fit(X[:warm],y[:warm]); rows=[]; snapshots=[]; weights=[]; oracle_calls=0
    def snapshot(t):
        return {'t':t,'rules':{r.id:(r.deployed_center.copy(),r.deployed_sigma.copy(),model.W[i+1].copy()) for i,r in enumerate(model.clouds)},'weights':model.weights.copy()}
    if track: snapshots.append(snapshot(0))
    for i,x in enumerate(X[warm:]):
        def oracle(_):
            nonlocal oracle_calls
            oracle_calls+=1; return int(y[warm+i])
        log=model.step(x,oracle,policy,force=None if mask is None else mask[i]); log['correct']=int(log['prediction']==y[warm+i]); log['true']=int(y[warm+i]); rows.append(log)
        if track:
            weights.append(model.weights.copy())
            if (i+1)%10==0 or i==len(X)-warm-1: snapshots.append(snapshot(i+1))
    assert oracle_calls==sum(r['queried'] for r in rows)
    summary={'seed':seed,'policy':policy,'theta':theta,'neuron':model.kind,'accuracy':float(np.mean([r['correct'] for r in rows])),'last100':float(np.mean([r['correct'] for r in rows[-100:]])),'labels':oracle_calls,'rate':oracle_calls/len(rows),'initial_rules':model.initial_rules,'final_rules':model.n_rules_,'birth_queries':sum(r['queried'] and r['birth'] for r in rows),'nonbirth_queries':sum(r['queried'] and not r['birth'] for r in rows),'samples':len(rows)}
    return model,rows,summary,snapshots,np.array(weights)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,default=42); p.add_argument('--n',type=int,default=900); p.add_argument('--warm',type=int,default=180); p.add_argument('--theta',type=float,default=.003); p.add_argument('--alpha',type=float,default=.5); p.add_argument('--neuron',default='auto'); p.add_argument('--method',choices=['alpha','integral'],default='alpha'); p.add_argument('--geometry',choices=['shadow','selected'],default='shadow'); p.add_argument('--drift',choices=['static','abrupt','gradual'],default='gradual'); p.add_argument('--output',default='example_output'); p.add_argument('--budget',type=int,default=16); args=p.parse_args()
    X,y,shift=stream(args.seed,args.n,args.warm,args.drift); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    kw=dict(neuron=args.neuron,method=args.method,geometry=args.geometry,alpha=args.alpha,budget=args.budget)
    m,a,sa,snap,weights=run(X,y,args.warm,args.theta,args.seed,track=True,**kw)
    _,f,sf,_,_=run(X,y,args.warm,args.theta,args.seed,policy='full',**kw)
    rng=np.random.default_rng(args.seed+99); mask=np.zeros(len(a),bool); mask[rng.choice(len(a),sa['labels'],replace=False)]=True
    _,r,sr,_,_=run(X,y,args.warm,args.theta,args.seed,policy='random',mask=mask,**kw)
    summaries=[sa,sf,sr]; print(json.dumps(summaries,indent=2)); (out/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
    with (out/'query_log.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=a[0].keys()); w.writeheader(); w.writerows(a)
    (out/'rules_full.txt').write_text('\n'.join(m.rules(NAMES))+'\n'); (out/'rules_compact.txt').write_text('\n'.join(m.rules(NAMES,.2))+'\n'); (out/'candidate_scores.json').write_text(json.dumps(m.candidate_scores,indent=2))
    from plots import plot_all
    plot_all(out,m,X,y,shift,args.warm,a,f,r,snap,weights,summaries,args.theta,args.alpha,args.method)
if __name__=='__main__': main()
