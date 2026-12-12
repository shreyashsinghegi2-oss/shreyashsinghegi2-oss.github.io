import sys, time, tracemalloc, numpy as np, scipy.sparse as sp
import skbio
from skbio.diversity import alpha_diversity
from skbio.diversity.alpha import shannon
from skbio.table._base import _table_to_numpy
from biom import Table

def make(n, m, dens, seed=0):
    rng = np.random.default_rng(seed)
    X = sp.random(n, m, density=dens, format="csr", random_state=seed,
                  data_rvs=lambda k: rng.integers(1, 50, k)).astype(np.int64)
    X = X[np.asarray(X.sum(1)).ravel() > 0]
    return X

def sparse_shannon(M):  # M: features x samples CSC/CSR (biom layout)
    S = M.tocsc()  # columns = samples
    tot = np.asarray(S.sum(0)).ravel()
    p = S.data / np.repeat(tot, np.diff(S.indptr))
    contrib = -p * np.log(p)
    out = np.zeros(S.shape[1])
    np.add.at(out, np.repeat(np.arange(S.shape[1]), np.diff(S.indptr)), contrib)
    return out

def measure(f):
    tracemalloc.start(); t = time.perf_counter(); r = f()
    dt = time.perf_counter() - t; pk = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop(); return r, dt, pk

if __name__ == "__main__":
    print("skbio", skbio.__version__, "numpy", np.__version__)
    for n, m, dens in [(5000,5000,.01),(10000,5000,.01),(20000,5000,.01),(20000,5000,.05),(20000,5000,.2)]:
        X = make(n, m, dens); n2 = X.shape[0]
        t = Table(X.T.tocsr(), [f"f{i}" for i in range(m)], [f"s{i}" for i in range(n2)])
        sp_mb = (X.data.nbytes + X.indices.nbytes + X.indptr.nbytes) / 1e6
        r1, t1, p1 = measure(lambda: alpha_diversity("shannon", t))
        (dense, _, _), tc, pc = measure(lambda: _table_to_numpy(t))
        _, tl, pl = measure(lambda: [shannon(c) for c in dense])
        del dense
        r2, t2, p2 = measure(lambda: sparse_shannon(t.matrix_data))
        print(f"{n2}x{m} dens={dens}: nnz={X.nnz} sparse={sp_mb:.1f}MB dense={n2*m*8/1e6:.0f}MB | "
              f"alpha_diversity {t1:.2f}s {p1:.0f}MB (toarray {tc:.2f}s {pc:.0f}MB, loop {tl:.2f}s) | "
              f"sparse {t2:.3f}s {p2:.0f}MB | maxdiff {np.max(np.abs(r1.values-r2)):.1e}")
