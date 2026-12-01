"""EFNN-Act educational reconstruction; label acquisition is a separate step.
See docs/METHOD.md for paper equations and explicit reconstruction choices.
"""
from dataclasses import dataclass
import numpy as np
from partitioning import Separability, adpa_initial
from specificity import assess, gaussian_specificity
from operators import activate, KINDS

@dataclass
class Cloud:
    id: int
    center: np.ndarray
    m2: np.ndarray
    n: int
    prior_sigma: np.ndarray
    deployed_center: np.ndarray
    deployed_sigma: np.ndarray

    def sigma(self):
        # One observation has no empirical dispersion: use initialized prior.
        return self.prior_sigma.copy() if self.n<=1 else np.maximum(np.sqrt(np.maximum(self.m2/self.n,0)),.025)
    def preview(self,x):
        delta=x-self.center; c=self.center+delta/(self.n+1); m2=self.m2+delta*(x-c)
        s=np.maximum(np.sqrt(np.maximum(m2/(self.n+1),0)),.025)
        return c,m2,s

class EFNNAct:
    def __init__(self,n_features,n_classes=2,theta=.003,alpha=.5,specificity_method='alpha',lambda_ff=.99,q0=1000.,neuron='auto',seed=42,domain_width=None,geometry='shadow',max_rules=None):
        if n_features<1 or n_classes<2 or not 0<lambda_ff<=1 or q0<=0 or theta<0 or (max_rules is not None and max_rules<1): raise ValueError('invalid settings')
        if neuron not in ('auto',*KINDS) or geometry not in ('shadow','selected'): raise ValueError('invalid neuron or geometry')
        self.d=n_features; self.C=n_classes; self.theta=theta; self.alpha=alpha; self.method=specificity_method; self.lam=lambda_ff; self.q0=q0; self.kind=neuron; self.geometry=geometry; self.max_rules=max_rules; self.rng=np.random.default_rng(seed)
        self.widths=None if domain_width is None else np.asarray(domain_width,float)
        self.clouds=[]; self.next_id=1; self.n=0; self.mean=np.zeros(self.d); self.m2=np.zeros(self.d); self.sep=Separability(self.d,'lofo'); self.weights=np.ones(self.d); self.W=None; self.P=None; self.n_queried=0; self.history=[]; self.candidate_scores={}; self.initial_n=0; self.initial_rules=0
    @property
    def n_rules_(self): return len(self.clouds)
    def _global_preview(self,x):
        n=self.n+1; delta=x-self.mean; mean=self.mean+delta/n; return n,mean,self.m2+delta*(x-mean)
    def _global_update(self,x): self.n,self.mean,self.m2=self._global_preview(x)
    def _validate_x(self,x):
        x=np.asarray(x,float)
        if x.shape!=(self.d,) or not np.all(np.isfinite(x)): raise ValueError('invalid input')
        return x
    def _label(self,y):
        if not isinstance(y,(int,np.integer)) or not 0<=y<self.C: raise ValueError('label must be integer in range(n_classes)')
        return int(y)
    def _add(self,c,m2,n,prior):
        cl=Cloud(self.next_id,c.copy(),m2.copy(),int(n),prior.copy(),c.copy(),prior.copy()); self.next_id+=1; cl.deployed_sigma=cl.sigma(); self.clouds.append(cl)
        if self.W is not None:
            self.W=np.vstack((self.W,np.zeros((1,self.C)))); P=np.zeros((len(self.W),len(self.W))); P[:-1,:-1]=self.P; P[-1,-1]=self.q0; self.P=P
        if self.max_rules is not None and self.n_rules_>self.max_rules:
            i=int(np.argmin([r.n for r in self.clouds[:-1]])); self.clouds.pop(i)
            if self.W is not None: self.W=np.delete(self.W,i+1,axis=0); self.P=np.delete(np.delete(self.P,i+1,axis=0),i+1,axis=1)
        return cl
    def _features(self,x,kind=None):
        return np.r_[1.,[activate(np.exp(-.5*((x-r.deployed_center)/r.deployed_sigma)**2),self.weights,kind or self.kind) for r in self.clouds]]
    def scores(self,x): return self._features(self._validate_x(x))@self.W
    def predict_one(self,x): return int(np.argmax(self.scores(x)))
    def predict(self,X): return np.array([self.predict_one(x) for x in X])
    def fit(self,X,y):
        X=np.asarray(X,float); y=np.asarray(y)
        if self.n or X.ndim!=2 or X.shape[1]!=self.d or not len(X) or len(X)!=len(y) or not np.all(np.isfinite(X)): raise ValueError('fit expects fresh model and valid nonempty batch')
        for x,t in zip(X,y): self._global_update(x); self.sep.update(x,self._label(t))
        self.initial_n=len(X); self.weights=self.sep.compute()
        if self.widths is None: self.widths=np.maximum(np.ptp(X,axis=0),.025)
        gaussian_specificity(np.ones(self.d)*.025,self.widths,self.alpha,self.method)
        centers,idx=adpa_initial(X); prior=np.maximum(np.sqrt(self.m2/self.n),.05)
        for i in range(len(centers)):
            g=X[idx==i]
            if len(g):
                c=g.mean(0); self._add(c,np.sum((g-c)**2,axis=0),len(g),prior)
        Y=np.eye(self.C)[y.astype(int)]
        # Exhaustive candidate diagnostic; choose type using warm-up data only.
        # Geometry and relevance are estimated on full warm-up, hence scores are
        # in-sample, not independent validation. Random order breaks ties.
        kinds=list(KINDS) if self.kind=='auto' else [self.kind]; self.rng.shuffle(kinds)
        best=-1
        for k in kinds:
            A=np.stack([self._features(x,k) for x in X]); w=np.linalg.pinv(A,rcond=1e-7)@Y; acc=float(np.mean(np.argmax(A@w,axis=1)==y)); self.candidate_scores[k]=acc
            if acc>best: best=acc; best_k=k; best_w=w
        self.kind=best_k; self.W=best_w; self.P=self.q0*np.eye(len(self.W)); self.initial_rules=self.n_rules_; return self
    def propose(self,x):
        """Pure x-only look-ahead; no call to an oracle and no model mutation."""
        x=self._validate_x(x); n,mean,m2=self._global_preview(x); var=max(float(m2.sum()/n),1e-12); radius=max(np.sqrt(var/2),.025)
        C=np.stack([c.center for c in self.clouds]); d=np.linalg.norm(C-x,axis=1); i=int(np.argmin(d)); r=self.clouds[i]
        ds=1/(1+np.sum((C-mean)**2,axis=1)/var); dx=1/(1+np.sum((x-mean)**2)/var)
        why='density_extreme' if dx>ds.max()+1e-12 or dx<ds.min()-1e-12 else ('outside_radius' if d[i]>radius else None)
        c,m,s=r.preview(x); e=assess(r.sigma(),s,self.widths,self.theta,birth=why is not None,alpha=self.alpha,method=self.method)
        return dict(e,cloud_id=r.id,index=i,birth=why is not None,birth_reason=why,center=c,m2=m,sigma=s,prior=np.maximum(np.sqrt(m2/n),.05),density=float(dx),radius=float(radius),distance=float(d[i]),old_center=r.center.copy(),old_sigma=r.sigma())
    def _rls(self,x,y):
        a=self._features(x); v=self.P@a; denom=self.lam+a@v
        if not np.isfinite(denom) or denom<=0: raise FloatingPointError('invalid RLS denominator')
        self.W+=np.outer(v/denom,np.eye(self.C)[y]-a@self.W); P=(self.P-np.outer(v,v)/denom)/self.lam; self.P=(P+P.T)/2
        if not np.isfinite(self.W).all() or not np.isfinite(self.P).all(): raise FloatingPointError('invalid consequent state')
    def step(self,x,oracle,policy='active',force=None):
        """Predict -> propose -> decide -> request label iff selected -> learn.
        `force` is only for the matched random baseline; no label is passed in.
        Returns pre-update prediction, query reason and post-update rule count.
        """
        x=self._validate_x(x); pred=self.predict_one(x); p=self.propose(x)
        if policy=='active': query=p['query']
        elif policy=='full': query=True
        elif policy=='random' and isinstance(force,(bool,np.bool_)): query=bool(force)
        else: raise ValueError('invalid policy/force')
        y=self._label(oracle(x)) if query else None # only access to target
        self._global_update(x); r=self.clouds[p['index']]; updated_id=r.id
        if p['birth']:
            if query:
                r=self._add(x,np.zeros(self.d),1,p['prior']); updated_id=r.id
        elif query or self.geometry=='shadow':
            r.center=p['center']; r.m2=p['m2']; r.n+=1
            if query: r.deployed_center=r.center.copy(); r.deployed_sigma=p['sigma'].copy()
        if query:
            self.sep.update(x,y); self.weights=self.sep.compute(); self._rls(x,y); self.n_queried+=1
        log={k:p[k] for k in ('reason','before','after','delta','birth','birth_reason','density','radius','distance')}
        log.update(t=self.n-self.initial_n,prediction=pred,queried=bool(query),rule_id=updated_id,n_rules=self.n_rules_,policy=policy,old_center=p['old_center'].tolist(),old_sigma=p['old_sigma'].tolist(),candidate_center=p['center'].tolist(),candidate_sigma=p['sigma'].tolist())
        self.history.append(log); return log
    def explain(self,x):
        x=self._validate_x(x); a=self._features(x); contrib=a[:,None]*self.W
        return {'prediction':int(np.argmax(contrib.sum(0))),'scores':contrib.sum(0),'bias':contrib[0],'rule_ids':[r.id for r in self.clouds],'activation':a[1:],'contribution':contrib[1:]}
    def rules(self,names=None,min_impact=0.):
        names=names or [f'x{i+1}' for i in range(self.d)]; conn={'AND':' AND ','OR':' OR '}.get(self.kind,' AGG_'+self.kind+' '); out=[]
        for i,r in enumerate(self.clouds):
            terms=[f'{names[j]} is Gaussian(center={r.deployed_center[j]:.3f}, sigma={r.deployed_sigma[j]:.3f}, impact={w:.3f})' for j,w in enumerate(self.weights) if w>=min_impact]
            out.append(f'R{r.id:03d} IF '+(conn.join(terms) or '[all terms hidden]')+' THEN class scores = '+np.array2string(self.W[i+1],precision=3)+f' (cloud support={r.n})')
        return out
