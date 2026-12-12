---
layout: post
title: "A 12 MB table, an 800 MB peak: profiling alpha diversity on sparse feature tables"
date: 2026-12-12
tags: [scikit-bio, scipy-sparse, numpy, performance, bioinformatics, python]
description: "I measured where the time and memory go when scikit-bio computes Shannon diversity on a sparse BIOM table, and what a sparse-aware version could look like. It's not just about vectorizing."
---

**TL;DR:** I profiled `skbio.diversity.alpha_diversity("shannon", table)` on a synthetic 20,000 × 5,000 BIOM table that's 1% nonzero. The table is about 12 MB in sparse form. The call peaks at about 800 MB, because the table is converted to a dense array first, and most of the run time goes to a per-sample Python loop. A version that works only on the nonzero entries gives the same values (to within 1e-14) in about 0.03 s and 37 MB. The more interesting result is the one I didn't expect: a fully vectorized *dense* version is slower and uses three times more memory than the current code. The win comes from sparsity, not from vectorizing.

This is an exploration, not a bug report. The conversion to dense is a known, documented stop-gap in scikit-bio, and I'll show the comment that says so.

---

## The question

Feature tables from amplicon and metagenomic sequencing are mostly zeros: each sample contains only a small share of all the features seen across a study. The BIOM format and `skbio.Table` store them as SciPy sparse matrices for exactly that reason.

So I wanted to know: when I hand a sparse table to `alpha_diversity()`, does it stay sparse? And if not, what does that cost as tables grow?

Setup for everything below: scikit-bio 0.7.4, NumPy 2.5.5, SciPy 1.18.1, biom-format 2.1.18, Python 3.13 on Linux. Peak memory is what `tracemalloc` sees (NumPy reports its allocations to it). Each number is a single run on one machine, so treat timings as ballpark. The scripts are linked at the end.

## Where the table goes dense

`alpha_diversity()` starts by normalising whatever you pass it:

```python
counts, ids, taxa = _ingest_table(counts, ids, taxa)
```

For a BIOM table, `_ingest_table` calls `_table_to_numpy`, which is short and honest about what it does:

```python
def _table_to_numpy(table):
    """Convert a Table to a dense representation.

    This is a stop-gap solution to allow current Table objects to interoperate
    with existing driver methods, until they transition to be "sparse" aware.

    """
    ...
    counts = table.matrix_data.T.toarray()
```

Then each sample is processed on its own:

```python
results = [func(c, **kwargs) for c in counts]
```

That's a reasonable design. It means every metric only has to handle one 1-D vector, which keeps the 40 metrics simple and easy to test. The cost is that memory follows the *dense* size of the table (samples × features × 8 bytes) and time follows the number of samples times the per-call overhead.

## Measuring it

I generated random sparse count tables (integer counts 1 to 49, uniform sparsity, empty samples dropped) and timed three things: the full `alpha_diversity` call, the dense conversion on its own, and the per-sample loop on its own.

| table | nonzero | sparse size | dense size | `alpha_diversity` | of which `toarray` | of which loop |
|---|---|---|---|---|---|---|
| 5,000 × 5,000 | 1% | 3.0 MB | 200 MB | 0.27 s, 201 MB | 0.04 s | 0.20 s |
| 10,000 × 5,000 | 1% | 6.0 MB | 400 MB | 0.56 s, 402 MB | 0.07 s | 0.44 s |
| 20,000 × 5,000 | 1% | 12.1 MB | 800 MB | 1.04 s, 804 MB | 0.13 s | 0.82 s |
| 20,000 × 5,000 | 5% | 60.1 MB | 800 MB | 1.21 s, 804 MB | 0.14 s | 0.99 s |
| 20,000 × 5,000 | 20% | 240.1 MB | 800 MB | 1.62 s, 804 MB | 0.18 s | 1.34 s |

Two things stand out.

**Memory tracks the dense size, not the data.** At 1% nonzero, the peak is 66 times the size of the sparse table. Doubling the samples doubles the peak, whatever the sparsity. That's fine at 20,000 samples on a laptop, but it's the term that grows.

**Time is mostly the loop, not the conversion.** `toarray()` is only 0.13 s of the 1.04 s. The other ~0.8 s is 20,000 calls to `shannon()`, about 40 µs each. With only around 50 nonzeros per sample, I'd guess most of that is fixed per-call overhead rather than arithmetic, though I didn't profile inside `shannon()` to confirm it.

## Attempt 1: just vectorize it (worse)

The obvious fix for "slow Python loop" is to vectorize. So I wrote Shannon over the whole dense matrix at once:

```python
def dense_vec(D):
    tot = D.sum(1, keepdims=True)
    p = D / tot
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(p > 0, -p * np.log(p), 0.0)
    return t.sum(1)
```

Same 20,000 × 5,000, 1% table, starting from an array that's *already dense*:

- **1.85 s and an extra 2,500 MB peak**, with results matching `shannon()` to 1.8e-15.

That's slower than the loop it replaces, and it needs about three times more memory on top of the 800 MB input. Each line makes a full 800 MB temporary (`p`, `np.log(p)`, the product, the `where` result), and `np.log` runs on 100 million entries when 99 million of them are zero. Vectorizing a dense computation over mostly-empty data just moves the waste from the interpreter into NumPy.

## Attempt 2: only touch the nonzeros

Shannon entropy is a sum over taxa that are present. Zeros contribute nothing (0 · log 0 is taken as 0). So the whole computation can run on the sparse matrix's `data` array:

```python
def sparse_shannon(M):            # BIOM layout: features x samples
    S = M.tocsc()                 # each column is a sample
    tot = np.asarray(S.sum(0)).ravel()
    p = S.data / np.repeat(tot, np.diff(S.indptr))
    contrib = -p * np.log(p)
    out = np.zeros(S.shape[1])
    np.add.at(out, np.repeat(np.arange(S.shape[1]), np.diff(S.indptr)), contrib)
    return out
```

Every array here has one entry per nonzero (or per sample), never per cell. Results against the real `alpha_diversity` output:

| table | nonzero | `alpha_diversity` | sparse version | max abs difference |
|---|---|---|---|---|
| 5,000 × 5,000 | 1% | 0.27 s, 201 MB | 0.010 s, 9 MB | 3.6e-15 |
| 10,000 × 5,000 | 1% | 0.56 s, 402 MB | 0.016 s, 18 MB | 3.1e-15 |
| 20,000 × 5,000 | 1% | 1.04 s, 804 MB | 0.027 s, 37 MB | 3.1e-15 |
| 20,000 × 5,000 | 5% | 1.21 s, 804 MB | 0.166 s, 181 MB | 1.3e-14 |
| 20,000 × 5,000 | 20% | 1.62 s, 804 MB | 0.713 s, 721 MB | 7.4e-14 |

At 1% nonzero it's roughly 40 times faster and uses about 20 times less memory. The differences are floating-point rounding from summing in a different order.

## Where it stops paying off

The last row matters as much as the first. At 20% nonzero, the sparse version's peak (721 MB) is close to the dense one (804 MB). That's because my version keeps several nnz-sized temporaries alive at once: `p`, `log(p)`, `contrib`, and two `np.repeat` index arrays, each 8 bytes per nonzero, on top of the CSC copy itself. With 20 million nonzeros, each of those arrays is 160 MB, so four or five of them come close to one dense array.

So "use sparse" isn't free:

- it wins big when tables are actually sparse, which typical feature tables are
- it needs care with temporaries (in-place operations, `np.bincount` with weights or `np.add.reduceat` instead of `np.add.at`, or processing samples in chunks) to stay ahead at higher density
- my version isn't tuned at all, so these numbers are a starting point, not a ceiling

## Why this isn't a quick patch

Shannon is the easy case. It's a single pass over present taxa. A sparse-aware `alpha_diversity` would need to handle:

- **Metrics that look at frequency counts**, like `chao1` and `ace`, which need "how many taxa have exactly 1 or 2 reads" per sample. That's a grouped count over `data` per column. Doable, but different code per metric.
- **Metrics that need the zeros**, or the total number of features, which have to be written to use `shape` instead of the stored entries.
- **Phylogenetic metrics** like `faith_pd`, which already have their own memory question open upstream ([#1518](https://github.com/scikit-bio/scikit-bio/issues/1518)).
- **Validation.** Today the counts are validated after they've been made dense (`_validate_counts_matrix` on the full array). A sparse path needs the same checks, but run on the stored values, without making a dense copy to do it.
- **The direction the library is already going.** scikit-bio has been adding Array API support so code can run on NumPy, PyTorch, JAX or CuPy. Any batched rewrite should fit that, not fight it.

That's why the comment calls the dense conversion a stop-gap and not a bug: making 40 metrics sparse-aware is a design job, not a one-line change.

## What I took away from it

1. **Measure the split before optimizing.** I assumed the dense conversion was the slow part. It was 12% of the time. Without timing the pieces separately I'd have optimized the wrong thing.
2. **Vectorizing isn't the same as being efficient.** The vectorized dense version was the worst of the three on both time and memory. Work proportional to the *data* beats work proportional to the *shape*.
3. **Sparse has a crossover.** Report the density your numbers were taken at. A 40× speedup at 1% and a 2× speedup at 20% are both true, and someone with dense data needs to know which one applies to them.
4. **Read the comments in the code.** The stop-gap docstring changed how I framed all of this. It's a known trade-off with a stated direction, and that's a much better starting point for a conversation with maintainers than "I found something slow".

## Reproduce it

- [`alpha_sparse_sweep.py`](/blog/code/sparse-alpha-diversity/alpha_sparse_sweep.py) generates the tables and prints every row of both tables above
- [`alpha_dense_vectorized.py`](/blog/code/sparse-alpha-diversity/alpha_dense_vectorized.py) runs the dense vectorized comparison (run it from the same folder)

You'll need `scikit-bio`, `biom-format` and `scipy`. The tables are synthetic with uniform random sparsity, so real tables (which are usually skewed, with a few very common features) will give different numbers. If you try this on a real dataset, I'd like to hear what you see.
