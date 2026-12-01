import unittest
import numpy as np
from specificity import gaussian_specificity, assess
from efnn_act import EFNNAct, Cloud
from operators import activate, KINDS
from demo import stream, run

class TestSpecificity(unittest.TestCase):
    def test_equation_36(self):
        s=np.array([.1,.2]); width=np.array([1.,2.]); a=.5
        self.assertAlmostEqual(gaussian_specificity(s,width,a),1-2*np.sqrt(-2*np.log(a))*.1)
    def test_integral_equation_34(self):
        self.assertAlmostEqual(gaussian_specificity([.1],[1],method='integral'),1-np.sqrt(2*np.pi)*.1)
    def test_monotonic_and_scale_invariant(self):
        self.assertGreater(gaussian_specificity([.1],[1]),gaussian_specificity([.2],[1]))
        self.assertAlmostEqual(gaussian_specificity([.1,.3],[1,2]),gaussian_specificity([1,3],[10,20]))
    def test_query_on_change_both_directions(self):
        for a,b in [(.1,.2),(.2,.1)]: self.assertTrue(assess([a],[b],[1],.01)['query'])
        self.assertFalse(assess([.1],[.1],[1],.01)['query'])
    def test_birth_override(self):
        self.assertTrue(assess([.1],[.1],[1],100,birth=True)['query'])
    def test_no_hidden_clipping(self):
        self.assertLess(gaussian_specificity([1],[1]),0)
        with self.assertRaises(ValueError): gaussian_specificity([.1],[0])
    def test_welford(self):
        X=np.array([[.2,.3],[.4,.4],[.7,.1]])
        c=X[:2].mean(0); m2=((X[:2]-c)**2).sum(0); cl=Cloud(1,c,m2,2,np.ones(2),c,np.ones(2)); cn,mn,s=cl.preview(X[2]); np.testing.assert_allclose(cn,X.mean(0)); np.testing.assert_allclose(s,X.std(0)); self.assertEqual(cl.n,2)

class TestModel(unittest.TestCase):
    def setUp(self):
        self.X,self.y,_=stream(42,160,50); self.m=EFNNAct(3,theta=.003,max_rules=8,seed=2,domain_width=np.ones(3)); self.m.fit(self.X[:50],self.y[:50])
    def test_preview_pure(self):
        m=self.m; W=m.W.copy(); centers=[r.center.copy() for r in m.clouds]; n=m.n
        m.propose(self.X[51]); self.assertEqual(m.n,n); np.testing.assert_array_equal(m.W,W)
        for c,r in zip(centers,m.clouds): np.testing.assert_array_equal(c,r.center)
    def test_rejected_does_not_consult_oracle(self):
        m=self.m; m.theta=10; x=m.clouds[len(m.clouds)//2].center.copy(); p=m.propose(x)
        # Force random skip independently of density. This must not touch labels.
        before=m.W.copy(); P=m.P.copy(); w=m.weights.copy(); dep=[(r.deployed_center.copy(),r.deployed_sigma.copy()) for r in m.clouds]
        def no_oracle(_): raise AssertionError('oracle accessed on skipped sample')
        m.step(x,no_oracle,'random',False); np.testing.assert_array_equal(m.W,before); np.testing.assert_array_equal(m.P,P); np.testing.assert_array_equal(m.weights,w)
        for r,(c,s) in zip(m.clouds,dep): np.testing.assert_array_equal(r.deployed_center,c); np.testing.assert_array_equal(r.deployed_sigma,s)
    def test_predict_before_learning(self):
        m=self.m; x=self.X[52]; before=m.predict_one(x); calls=[]
        def oracle(_): calls.append(1); return int(self.y[52])
        log=m.step(x,oracle,'full'); self.assertEqual(log['prediction'],before); self.assertEqual(len(calls),1)
    def test_birth_query_and_matrix_shapes(self):
        m=self.m; m.theta=100; x=np.ones(3)*10.; self.assertTrue(m.propose(x)['birth']); log=m.step(x,lambda _:1); self.assertTrue(log['queried']); self.assertEqual(m.W.shape,(m.n_rules_+1,2)); self.assertEqual(m.P.shape,(m.n_rules_+1,)*2)
    def test_explanation_exact(self):
        e=self.m.explain(self.X[51]); np.testing.assert_allclose(e['bias']+e['contribution'].sum(0),self.m.scores(self.X[51])); self.assertEqual(e['prediction'],self.m.predict_one(self.X[51]))
    def test_operator_bounds(self):
        for k in KINDS:
            for a in [[0.,0.],[1.,1.],[.2,.8]]: self.assertTrue(0<=activate(a,[.8,.4],k)<=1)
    def test_active_oracle_counts_and_budget(self):
        m,rows,s,_,_=run(self.X,self.y,50,.003,2,budget=8)
        self.assertEqual(s['labels'],sum(r['queried'] for r in rows)); self.assertLessEqual(m.n_rules_,8); self.assertTrue(all(r['queried'] for r in rows if r['birth'])); self.assertTrue(all(r['queried']==(r['delta']>=.003) for r in rows if not r['birth']))
    def test_active_skip_when_redundant(self):
        m=self.m; m.theta=100; x=None
        for candidate in self.X[50:]:
            if not m.propose(candidate)['birth']: x=candidate; break
        self.assertIsNotNone(x)
        def oracle(_): raise AssertionError('unexpected label request')
        old=m.W.copy(); out=m.step(x,oracle); self.assertFalse(out['queried']); np.testing.assert_array_equal(m.W,old)

if __name__=='__main__': unittest.main()
