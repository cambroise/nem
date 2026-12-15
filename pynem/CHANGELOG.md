# Changelog

All notable changes to **pynem** are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres
to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.6.3] — 2026-12-15

### Added
- `MFL`, the mean-field likelihood, in the criteria: `M` with each node's class prior normalised by the class proportions, as the E-step does. `M` counts the prior twice, once in `Z` and once in `D`; `MFL` equals `L` at $\beta = 0$ (#16).

## [0.6.2] — 2026-12-01

### Changed
- Stable sorts in `init="sort"` and the empty-class revival, so tied values are
  ordered the same way on every CPU (#12).
- Numba defaults to its fork-safe threading layer, so a worker pool started
  after a fit doesn't hang. `NUMBA_THREADING_LAYER` still overrides it (#13).
- The `fast` extra installs `tbb` on Linux x86_64 and Windows AMD64. Where Numba
  can load it, fits can also run from concurrent threads (#13).
- `threadpoolctl` is a required dependency (#13).

### Added
- `set_threads(n)` caps the Numba threads at `n` and keeps BLAS on one thread;
  without Numba, it caps BLAS at `n` threads (#13).

### Removed
- Python 3.9 support (#14).

## [0.6.1] — 2026-10-23

Performance release (contributed by Teo Lemane, #9). No change to the
clustering results.

### Changed
- **Faster, leaner fit**: Numba kernels for the log-densities (Normal, Laplace,
  Bernoulli, MAG-aware Bernoulli) and for the M-step inertia accumulation; the
  NaN mask and NaN-filled copy of `X` are computed once per run instead of being
  reallocated at every iteration. On `partition_pangenome` (Apple M4 Max,
  Numba 0.64, best of several runs, v0.6.0 → v0.6.1):

  | Pangenome (families × genomes) | Time | Peak memory during fit |
  |---|---|---|
  | *Chlamydia* (real), 1086 × 53 | 20 → 13 ms (×1.5) | — |
  | simulated, 5000 × 100 | 169 → 96 ms (×1.8) | — |
  | simulated, 20000 × 200 | 0.91 → 0.41 s (×2.2) | — |
  | simulated, 50000 × 500 | 4.3 → 1.6 s (×2.7) | 1.30 GiB → 0.51 GiB (RSS) |

  The gain grows with data size; small Gaussian problems are unchanged.
  Partitions are identical to v0.6.0, the PPanGGOLiN reproduction tests pass,
  and results do not depend on the number of Numba threads. Without Numba the
  pure-NumPy path is used as before.

### Added
- `benchmarks/ppanggolin_profile.py` profiling script (pyinstrument / cProfile)
  and an optional `profile` extra.

## [0.6.0] — 2026-06-10

First release published to PyPI. Packaging, tooling and a complete
scikit-learn-style API; no change to the clustering behaviour.

### Added
- Complete **scikit-learn-style API** on `NEM` (implemented manually, no
  scikit-learn dependency): `get_params` / `set_params`, `predict(X)` /
  `transform(X)` to classify new feature vectors via the fitted mixture (data
  likelihood only — the MRF spatial term is excluded for points outside the
  training graph), `fit_predict`, and `score` (mixture log-likelihood).
- Optional `viz` extra: matplotlib is no longer a hard dependency. Install
  `pynem[viz]` for plotting; `import pynem` works without matplotlib (lighter on
  headless servers). Plotting functions raise a clear error if it is missing.
- Documentation site (MkDocs-Material + mkdocstrings autodoc), Read the Docs
  ready (`.readthedocs.yaml`).
- `CHANGELOG.md` and `CITATION.cff`.

### Changed
- **Packaging**: PyPI-ready metadata (PEP 639 license, classifiers, project
  URLs), single-sourced version, `LICENSE` file, and a Trusted-Publishing
  workflow.
- Continuous integration (GitHub Actions): lint (ruff) + a test matrix on Python
  3.9–3.13; ruff configuration in `pyproject.toml`.

## [0.5.0] — 2026-06-10

### Added
- **MAG-aware completeness** (mOTUpan-style): per-genome `completeness` for the
  Bernoulli model. An absence in an incomplete genome is forgiven
  (`P(x=1) = mu_kj * gamma_j`), so incomplete metagenome-assembled genomes no
  longer collapse the persistent class. `NEM(completeness=...)` and
  `partition_pangenome(completeness=...)`.
- `completeness="auto"`: self-estimate completeness from the data (no CheckM) by
  iterative re-estimation from the inferred persistent set (mOTUpan Eq. 6).

## [0.4.0] — 2026-06-05

### Added
- **Weighted NEM**: per-variable `feature_weights` (`NEM`) and per-genome
  `genome_weights` (`partition_pangenome`) to down-weight redundant features.
- `pynem.genome_weights(...)`: derive the weights automatically by grouping the
  genomes with Jaccard distance + UPGMA (`pynem.weights`), choosing the number of
  groups by a hand-rolled silhouette (no scikit-learn dependency).

## [0.3.1] — 2026-06-05

### Added
- Input validation in `fit` (graph required, contiguous `0..N-1` node labels,
  `1 <= K <= N`) with clear errors.

### Changed
- Split the overloaded `EPSILON` into named floors (`PROB_FLOOR`, `VAR_FLOOR`,
  `ZERO_DISP_TOL`, `DIV_GUARD`); values unchanged.
- Cache `log(p_k f_k)` once per iteration (shared between the E-step and the
  criteria).

## [0.3.0]

### Added
- `pynem.partition_pangenome`: a PPanGGOLiN-faithful pipeline reproducing the
  embedded NEM C core element-wise (validated against `run_partitioning`).
- k-means++ recovery of collapsed (empty) classes.

### Changed
- Performance: sparse CSR adjacency (`spatial.py`, contexts = `A @ C`),
  vectorised densities, and an optional Numba JIT of the sequential E-step
  (`pynem[fast]`) with a pure-Python fallback.

## [0.2.0]

- PPanGGOLiN vendored as a git submodule for cross-validation.

## [0.1.0]

- Initial standalone `pynem` package: the NEM algorithm (Normal / Laplace /
  Bernoulli families, `nem`/`ncem`/`gem`, dispersion and proportion models),
  with a scikit-learn-style API, I/O for `.str`/`.dat`/`.nei`, and visualization.

[Unreleased]: https://github.com/cambroise/nem/compare/pynem-v0.6.3...HEAD
[0.6.3]: https://github.com/cambroise/nem/compare/pynem-v0.6.2...pynem-v0.6.3
[0.6.2]: https://github.com/cambroise/nem/compare/pynem-v0.6.1...pynem-v0.6.2
[0.6.1]: https://github.com/cambroise/nem/compare/pynem-v0.6.0...pynem-v0.6.1
[0.6.0]: https://github.com/cambroise/nem/compare/pynem-v0.5.0...pynem-v0.6.0
[0.5.0]: https://github.com/cambroise/nem/releases/tag/pynem-v0.5.0
[0.4.0]: https://github.com/cambroise/nem/releases/tag/pynem-v0.4.0
[0.3.1]: https://github.com/cambroise/nem/releases/tag/pynem-v0.3.1
[0.3.0]: https://github.com/cambroise/nem/releases/tag/pynem-v0.3.0
[0.2.0]: https://github.com/cambroise/nem/releases/tag/pynem-v0.2.0
[0.1.0]: https://github.com/cambroise/nem/releases/tag/pynem-v0.1.0
