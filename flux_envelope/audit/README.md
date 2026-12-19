Spatial heat recovery | 19 December 2026 | numerical audit
=========================================================
Read [the proof](heat_novelty_theory.md) or [the PDF](heat_novelty_theory.pdf). Sections 10–13 contain the new time-discretization
counterexample and matched baseline comparison. The accompanying PDF also
includes a plot of the data from the two cn_*.csv files.

Run in a copy of this directory. The scripts overwrite their own named CSV files.
Tested on Python 3.12, NumPy 2.3.5, SciPy 1.17.0, mpmath 1.3.0 and a C11 compiler.
The scripts are self contained. No credentials, model downloads or GitHub
operations are required. heat_pair.py and recovery_lp.py are shared imports.

### 1  python3 heat_flux_study.py --compare
   flux_pairs.csv checks the exact observation construction at five values of m.
   flux_runs.csv has 576 Gaussian and 18 deterministic runs.
   flux_summary.csv contains the means and standard errors of section 9.

### 2  python3 cn_pair_audit.py
   cn_pair.csv contains original-cell observation gaps computed with mp.dps=62,
   Talbot references (two degrees), double-precision time integration, and a
   homogeneous-medium check. Large relative errors in small differences are
   expected at the finest grid in double precision. See cn_log.txt.

### 3  Run the extended-precision solver

```sh
cc -O3 -std=c11 pair_extended.c -lm -o pair_extended
./pair_extended > cn_extended.csv
```

   These time-stepping results are the ones used in section 12 in combination
   with the Talbot reference values from step 2. This build used 64 mantissa
   bits for long double. Some platforms do not extend precision for long double.
   The result of dividing the two heat differences is not an error ratio between
   two inverse methods. n=2N is the fine grid size in these tests.

### 4  python3 matched_neumann.py
   matched_neumann.csv and stdout cover all 24 inputs of section 13.
   The H1 estimators were separately implemented with the constants, input
   normalization, seeds, time horizon and meshes of GitHub revision fa4e21f.
   The aggregate reference values in baseline_reference.csv come from the
   neumann_4x_fine_recheck cases in v6_experiments/results.json. Column order
   for the recheck is H1 flux, then H1 Neumann OLS.
   https://github.com/freezeng123456/spatial-heat-recovery/tree/fa4e21f/v6_experiments

### 5  python3 verify_audit.py
   Consistency and regression checks on the numerical tables. These do not prove
   an asymptotic rate or a minimax lower bound. To view the order plot without
   rerunning Python, open gap_order.svg.
