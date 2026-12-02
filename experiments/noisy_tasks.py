"""Noisy-task covariance experiments in Frobenius-orthonormal coordinates.

Independent implementation of Section 4 of the December 2 team draft.
No estimator is given the true covariance; truth is used only for loss and CRB.
"""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import numpy as np


def basis(p):
    mats = []
    for i in range(p):
        for j in range(i, p):
            b = np.zeros((p, p))
            b[i, j] = b[j, i] = 1 if i == j else 1 / np.sqrt(2)
            mats.append(b)
    return np.array(mats)


def covariance(p, case):
    if case == 'identity':
        return np.eye(p)
    if case == 'correlated':
        return .35 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    if case == 'unequal':
        return np.diag(np.linspace(.5, 1.5, p))
    raise ValueError(case)


def clip(a):
    vals, vecs = np.linalg.eigh((a + a.T) / 2)
    return (vecs * np.clip(vals, .25, 4)) @ vecs.T


def system(x, y, noise, pilot=None, chunk=256):
    # Full residual matrices preserve the factor of two on off-diagonals.
    p = x.shape[-1]
    b = basis(p)
    gram = np.zeros((len(b), len(b)))
    rhs = np.zeros(len(b))
    for start in range(0, len(x), chunk):
        xx = x[start:start+chunk]
        a = np.einsum('tni,kij,tmj->tknm', xx, b, xx, optimize=True) / p
        if y is not None:
            yy = y[start:start+chunk]
            residual = yy[:, :, None] * yy[:, None, :] - noise * np.eye(x.shape[1])
        if pilot is not None:
            sigma = xx @ pilot @ xx.transpose(0, 2, 1) / p + noise * np.eye(x.shape[1])
            inv_chol = np.linalg.solve(np.linalg.cholesky(sigma), np.broadcast_to(np.eye(x.shape[1]), sigma.shape))
            a = inv_chol[:, None] @ a @ inv_chol[:, None].transpose(0, 1, 3, 2)
            if y is not None:
                residual = inv_chol @ residual @ inv_chol.transpose(0, 2, 1)
        aa = a.transpose(0, 2, 3, 1).reshape(-1, len(b))
        gram += aa.T @ aa
        if y is not None:
            rhs += aa.T @ residual.reshape(-1)
    return gram, rhs


def checked_solve(gram, rhs):
    eig = np.linalg.eigvalsh(gram)
    if eig[-1] <= 0 or eig[0] <= 1e-12 * eig[-1]:
        raise ValueError('Moment system is rank deficient or ill-conditioned; increase L.')
    return np.linalg.solve(gram, rhs), float(eig[-1] / eig[0])


def estimate(x, y, noise):
    b = basis(x.shape[-1])
    g, r = system(x, y, noise)
    theta, cond = checked_solve(g, r)
    ls = np.einsum('k,kij->ij', theta, b)
    g, r = system(x, y, noise, clip(ls))
    theta, wcond = checked_solve(g, r)
    return ls, np.einsum('k,kij->ij', theta, b), cond, wcond


def fisher_crb(x, omega, noise):
    g, _ = system(x, None, noise, omega)
    inverse, cond = checked_solve(g / 2, np.eye(len(g)))
    return float(np.trace(inverse)), cond


def run_setting(p, n, tasks, reps, noise, case, seed):
    omega = covariance(p, case)
    losses = []
    crbs = []
    conditions = []
    for rep in range(reps):
        # Keyed streams make configurations independent of CLI ordering.
        key = [seed, p, n, tasks, rep, ['identity','correlated','unequal'].index(case), int(round(noise*1000000))]
        rng = np.random.default_rng(np.random.SeedSequence(key))
        x = rng.normal(size=(tasks, n, p))
        beta = rng.normal(size=(tasks, p)) @ np.linalg.cholesky(omega).T / np.sqrt(p)
        y = np.einsum('tnp,tp->tn', x, beta) + np.sqrt(noise)*rng.normal(size=(tasks, n))
        ls, rw, c, wc = estimate(x, y, noise)
        losses.append([np.sum((ls-omega)**2), np.sum((rw-omega)**2)])
        crb, fc = fisher_crb(x, omega, noise)
        crbs.append(crb)
        conditions.append(max(c, wc, fc))
    losses = np.array(losses)
    scale = tasks * n * (n+1) / p**4
    return dict(p=p,n=n,L=tasks,repetitions=reps,noise_variance=noise,case=case,
                ls_mse=losses[:,0].mean(),rw_mse=losses[:,1].mean(),
                ls_se=losses[:,0].std(ddof=1)/np.sqrt(reps),rw_se=losses[:,1].std(ddof=1)/np.sqrt(reps),
                ls_normalized=scale*losses[:,0].mean(),rw_normalized=scale*losses[:,1].mean(),
                crb_mean=np.mean(crbs),crb_normalized=scale*np.mean(crbs),
                crb_se=np.std(crbs,ddof=1)/np.sqrt(reps),max_condition=max(conditions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--p',type=int,default=8)
    parser.add_argument('--n',type=int,nargs='+',default=[1,2,4,8])
    parser.add_argument('--multipliers',type=int,nargs='+',default=[1,4])
    parser.add_argument('--repetitions',type=int,default=20)
    parser.add_argument('--noise',type=float,default=1)
    parser.add_argument('--cases',nargs='+',choices=['identity','correlated','unequal'],default=['identity','correlated','unequal'])
    parser.add_argument('--seed',type=int,default=20261202)
    parser.add_argument('--output',type=Path,default=Path('results/local/noisy'))
    args = parser.parse_args()
    if args.p<2 or any(n<1 or n>args.p for n in args.n) or args.repetitions<2 or not np.isfinite(args.noise) or args.noise<0 or any(c<1 for c in args.multipliers):
        parser.error('Require p>=2, 1<=n<=p, repetitions>=2, finite noise>=0 and multipliers>=1.')
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for case in args.cases:
        for n in args.n:
            for c in args.multipliers:
                tasks = int(c*5*args.p**4/(n*(n+1)))
                row=run_setting(args.p,n,tasks,args.repetitions,args.noise,case,args.seed)
                rows.append(row)
                print(f'{case} p={args.p} n={n} L={tasks} normalized={row["rw_normalized"]:.3f}',flush=True)
                with (args.output/'errors.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    metadata=vars(args).copy(); metadata['output']=str(args.output)
    metadata.update(python=platform.python_version(),numpy=np.__version__,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),loss='unnormalized squared Frobenius',crb='conditional-design local unbiased benchmark, averaged across repetitions')
    (args.output/'run.json').write_text(json.dumps(metadata,indent=2)+'\n')

if __name__ == '__main__':
    main()
