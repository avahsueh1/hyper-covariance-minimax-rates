import unittest
import numpy as np
from experiments.noisy_tasks import basis, system, estimate, fisher_crb, checked_solve, run_setting

class NoisyTaskTests(unittest.TestCase):
    def test_orthonormal_coordinates(self):
        b=basis(4).reshape(10,-1)
        np.testing.assert_allclose(b@b.T,np.eye(10),atol=1e-14)

    def test_noiseless_full_observation_matches_sample_covariance(self):
        rng=np.random.default_rng(2); p=3; count=40
        x=np.tile(np.sqrt(p)*np.eye(p),(count,1,1)); y=rng.normal(size=(count,p))
        ls,rw,_,_=estimate(x,y,0)
        expected=y.T@y/count
        np.testing.assert_allclose(ls,expected,atol=1e-12)
        np.testing.assert_allclose(rw,expected,atol=1e-12)
        crb,_=fisher_crb(x,np.eye(p),0)
        self.assertAlmostEqual(crb,(p*p+p)/count)

    def test_noise_subtraction(self):
        x=np.tile(np.sqrt(2)*np.eye(2),(3,1,1)); y=np.array([[1.,2.],[3.,1.],[0.,2.]])
        ls,_,_,_=estimate(x,y,.2)
        np.testing.assert_allclose(ls,y.T@y/3-.2*np.eye(2),atol=1e-12)

    def test_weighted_system_agrees_with_explicit_objective(self):
        rng=np.random.default_rng(3); x=rng.normal(size=(5,2,3)); y=rng.normal(size=(5,2)); pilot=np.diag([.5,1,2])
        g,r=system(x,y,.7,pilot,chunk=2)
        theta=rng.normal(size=6); a=np.einsum('k,kij->ij',theta,basis(3))
        def obj(a):
            total=0
            for xx,yy in zip(x,y):
                w=np.linalg.inv(xx@pilot@xx.T/3+.7*np.eye(2))
                e=np.outer(yy,yy)-.7*np.eye(2)-xx@a@xx.T/3
                total+=np.trace(w@e@w@e)
            return total
        self.assertAlmostEqual(obj(a)-obj(np.zeros((3,3))),theta@g@theta-2*theta@r,places=10)

    def test_unidentifiable_design_rejected(self):
        with self.assertRaises(ValueError):
            checked_solve(np.diag([1.,0.]),np.ones(2))

    def test_reproducible_small_run(self):
        first=run_setting(3,2,80,3,1,'correlated',9)
        self.assertEqual(first,run_setting(3,2,80,3,1,'correlated',9))

if __name__=='__main__': unittest.main()
