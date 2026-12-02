# Replication package

This repository is the replication package for *Mutation Testing Deployment-Gate Enforcement Logic Across
Fairness, Security and Compliance Gates* (O. Olowe). It contains the three gates, their test suites, the mutation
harnesses, the frozen inputs, and every raw result reported in the paper.

There are three levels of checking, from seconds to hours.

## 1. Check the reported numbers (seconds, no installation beyond Python)

```bash
python scripts/check_paper_numbers.py
```

This counts every headline number in the paper directly from the raw result files (mutant counts, kills,
survivors, the hand classification of survivors) and prints `PASS` or `FAIL` next to each. It needs only the
Python standard library.

## 2. Run the test suites (about a minute)

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements-replication.txt
git lfs pull                      # FairCVdb and the trained models are stored with Git LFS
python -m pytest tests/ -v
```

Python 3.11.9 was used for every result. `requirements-replication.txt` pins the exact package versions,
including `cosmic-ray==8.7.0`. The committed fairness suite took 11.3 to 17.6 seconds per run over five runs
(`scripts/ci_cost_repeated_results.json`); the security and compliance suites are smaller.

## 3. Re-run the whole mutation study from scratch (long)

```bash
bash scripts/rerun_all_mutation_checks.sh
```

This re-runs the test suite, the hand-selected and rule-generated mutants on all three gates, and the
cosmic-ray pass on each gate, writing new files ending in `_run3`. cosmic-ray edits the gate module in place
while it runs, so nothing else should run against `src/` at the same time; the script ends with
`git status --short src/` so you can confirm every gate file was restored. On the author's laptop the
fairness-gate cosmic-ray pass alone took 176 to 227 seconds per run (`scripts/ci_cost_repeated_results.json`).
The outcome of the author's own run 3, including two run glitches that were investigated, is recorded at the end
of `mutation_study/cosmic_ray_run1_survivors.md`.

The vulnerability scans used by the security gate are frozen in `data/security_scans/`, so the security gate's
results do not change as the OSV database changes. `scripts/snapshot_osv_scans.py` shows how they were made;
re-running it needs internet access and will give different results on a later date.

## Where each result comes from

| Paper | Script | Raw result |
| --- | --- | --- |
| 3.4, the inverted-assertion defect | `src/deployment_gate.py` | the fix is commit `97e7399` ("Fix inverted assertion in deployment gate test"), merged as pull request #2 (`70c59ac`) |
| 4.1 RQ1, fairness classification | `tests/test_fairness.py`, `scripts/verify_metric_formulas.py`, `scripts/verify_aequitas_formulas.py` | `scripts/metric_verification_results.json`, `scripts/aequitas_verification_results.json` |
| 4.2 RQ2, gate decisions | `tests/test_deployment_gate.py`, `tests/test_gate_boundary_cases.py` | test output |
| 4.3 hand-selected mutants | `scripts/mutation_test_gate.py` | `scripts/mutation_results.json` |
| 4.4 tool-generated mutants (fairness) | cosmic-ray, `mutation_study/cr_config.toml` | `mutation_study/cosmic_ray_results.txt` |
| 4.5 rule-generated sweep | `scripts/systematic_test_adequacy_mutants.py` | `scripts/systematic_test_adequacy_results.json` |
| 4.6 feature-blinded and intersectional checks | `scripts/blinded_feature_experiment.py`, `scripts/intersectional_fairness_check.py` | `scripts/blinded_feature_results.json`, `scripts/intersectional_fairness_results.json` |
| 4.7 real CI enforcement | `.github/workflows/fairness-tests.yml` | GitHub Actions run history |
| 4.8 RQ4, security and compliance gates | `scripts/cross_gate_mutation_study.py`, cosmic-ray with `cr_config_security.toml` and `cr_config_compliance.toml` | `scripts/cross_gate_mutation_results_run1.json`, `mutation_study/cosmic_ray_dump_*.jsonl`, `mutation_study/cosmic_ray_run1_survivors.md` |
| 8, CI and mutation-testing cost | `scripts/measure_ci_cost.py`, `scripts/measure_ci_cost_repeated.py` | `scripts/ci_cost_results.json`, `scripts/ci_cost_repeated_results.json` |

## Licence and data

Code: MIT (see `LICENSE`). FairCVdb is by Peña et al. (2020) and is distributed under its own terms in
`data/FairCVtest/`; please cite their paper when using it.
