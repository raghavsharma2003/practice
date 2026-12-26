"""Independent small-problem checks in square-root and probability coordinates."""
import unittest
import numpy as np
import clarabel as cl
from scipy import sparse
from scipy.special import softmax
from ceiling import h2,Cone
from score import match

class Check(unittest.TestCase):
    def test_sharp(self):
        rng=np.random.default_rng(103)
        for n in [3,5,8,11]:
            for repeat in range(8):
                l=np.sort(rng.normal(size=n))[::-1]
                if repeat%2:l[1]=l[0]
                p=softmax(l)
                b=softmax(rng.normal(size=n))
                for d in [.002,.05,1.]:
                    q=Cone(l).nearest(b,p,d)
                    self.assertLessEqual(h2(q,p),d+1e-9)
                    self.assertAlmostEqual(q.sum(),1.)
                    self.assertTrue(np.all(q[:-1]>=q[1:]))
                    if l[1]==l[0]:self.assertEqual(q[1],q[0])
                    # Independent convex QCQP: linear objective on a ball,
                    # linear order and budget restrictions. Radial expansion
                    # preserves feasibility and strictly improves objective.
                    A=-np.diff(np.eye(n),axis=0)
                    C=A[l[:-1]>l[1:]]
                    x,y=np.sqrt(p),np.sqrt(b)
                    # Clarabel solves Az+s=b where slack s belongs to the cones.
                    Aeq=A[l[:-1]==l[1:]]
                    ge=np.vstack([C,np.eye(n),x])
                    mat=np.vstack([Aeq,-ge,np.zeros(n),-np.eye(n)])
                    rhs=np.r_[np.zeros(len(Aeq)+len(ge)-1),d-1,1,np.zeros(n)]
                    cones=[cl.ZeroConeT(len(Aeq)),cl.NonnegativeConeT(len(ge)),cl.SecondOrderConeT(n+1)]
                    opt=cl.DefaultSettings()
                    opt.verbose=False
                    sol=cl.DefaultSolver(sparse.csc_matrix((n,n)),-y,
                        sparse.csc_matrix(mat),rhs,cones,opt).solve()
                    self.assertEqual(sol.status,cl.SolverStatus.Solved)
                    self.assertAlmostEqual(1+sol.obj_val,h2(b,q),delta=1e-7)
    def test_near_zero(self):
        l=np.zeros(3)
        p=softmax(l)
        np.testing.assert_allclose(Cone(l).nearest(softmax(np.arange(3)),p,1e-33),p)
        a,z=match(l,p,np.arange(3),0.,True)
        self.assertEqual(a,0.)
        np.testing.assert_array_equal(z,l)
    def test_order(self):
        l=np.array([3.,-7.,1.,1.])
        p=softmax(l)
        b=p[::-1]
        np.testing.assert_allclose(Cone(l).nearest(b),Cone(2*l+100).nearest(b))
        np.testing.assert_allclose(Cone(l).nearest(b,p,0),p,atol=1e-12)
        np.testing.assert_allclose(Cone(l).nearest(p),p)
        np.testing.assert_allclose(Cone(l*0).nearest(b),np.ones(4)/4)
    def test_match(self):
        l=np.array([1.,2.,3.,4.])
        p=softmax(l)
        a,z=match(l,p,-l,.05,True)
        self.assertAlmostEqual((p*np.log(p/softmax(z))).sum(),.05,places=10)
        with self.assertRaises(ValueError):match(l,p,l*0,.05,True)
if __name__=='__main__':unittest.main()
