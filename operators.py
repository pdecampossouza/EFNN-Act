"""Six logical neuron families in Table 3. Explicit operator conventions.
Reuse of educational operators, not a copy of third-party library code.
"""
import numpy as np
KINDS=('AND','OR','UNI','NULL','UNINULL','NULLUNI')

def activate(a,w,kind,g=.5):
    a=np.asarray(a,float); w=np.asarray(w,float)
    if kind=='AND': return float(np.prod(1-w*(1-a)))
    if kind=='OR': return float(1-np.prod(1-w*a))
    if kind in ('UNI','NULL'):
        b=w*a+(1-w)*g
        def pair(x,y):
            if kind=='UNI':
                if x<=g and y<=g: return x*y/g
                if x>=g and y>=g: return g+(1-g)*(1-(1-(x-g)/(1-g))*(1-(y-g)/(1-g)))
                return min(x,y) # conjunctive uninorm convention
            if x<=g and y<=g: return g*(1-(1-x/g)*(1-y/g))
            if x>=g and y>=g: return g+(x-g)*(y-g)/(1-g)
            return g
        v=b[0]
        for z in b[1:]: v=pair(v,z)
        return float(np.clip(v,0,1))
    if kind=='UNINULL':
        # Valid interior ordinal-sum special case: g1=0, g2=1, beta=g.
        # Cross-region beta. Transform inside normalized local intervals.
        if np.any(a==g) or (np.any(a<g) and np.any(a>g)): return float(g)
        if np.all(a<g): return float(g*(1-np.prod(1-w*a/g)))
        return float(g+(1-g)*np.prod(1-w*(1-a)/(1-g)))
    if kind=='NULLUNI':
        # Table 3 interior null-uninorm; complement impact for the historical
        # lattice transformation (w=1 in that formula neutralizes membership).
        u,e=.3,.7; b=np.minimum(np.minimum(np.maximum(1-w,a),np.maximum(w,u)),np.maximum(a,u))
        def pair(x,y):
            if x>e and y>e: return 1.
            if u<=x<=e and u<=y<=e: return min(x,y)
            if (0<x<u and 0<y<u) or (x<u and u<=y<=e) or (y<u and u<=x<=e): return u
            return max(x,y)
        v=b[0]
        for z in b[1:]: v=pair(v,z)
        return float(v)
    raise ValueError('unknown neuron')
