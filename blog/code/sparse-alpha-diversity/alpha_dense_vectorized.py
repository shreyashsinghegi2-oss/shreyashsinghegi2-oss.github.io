import time, tracemalloc, numpy as np, sys
sys.path.insert(0, ".")
from alpha_sparse_sweep import make, measure
from skbio.diversity.alpha import shannon
X = make(20000, 5000, .01); D = X.toarray()
def dense_vec(D):
    tot = D.sum(1, keepdims=True); p = D / tot
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(p > 0, -p * np.log(p), 0.0)
    return t.sum(1)
r, dt, pk = measure(lambda: dense_vec(D))
ref = np.array([shannon(c) for c in D])
print(f"dense vectorized (input already dense): {dt:.2f}s extra peak {pk:.0f}MB maxdiff {np.max(np.abs(r-ref)):.1e}")
