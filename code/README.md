# Reference code (simulation and artifact scripts)

> **Status (August 2026):** The frozen artifacts in `../paper_artifacts/` were generated under an earlier price-impact implementation. This code is retained as the current reference implementation, but it is not a verified replication path for those archived artifacts or for the numerical claims in the manuscript.

## Install

```bash
python -m venv .venv
# activate the venv:
# - Windows PowerShell: .venv\Scripts\Activate.ps1
# - macOS/Linux:       source .venv/bin/activate
pip install -e .
```

## Generate reference-code artifacts

```bash
python -m scripts.build_paper_artifacts --help
python -m scripts.build_paper_artifacts --config configs/paper_baseline.yaml --mode baseline_regimes --seeds 50
```

## Moment-match vignette (SPY)

```bash
python -m scripts.estimate_moment_match --help
python -m scripts.estimate_moment_match --ticker SPY
```
