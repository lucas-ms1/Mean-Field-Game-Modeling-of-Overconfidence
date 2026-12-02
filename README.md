# Mean Field Game Modeling of Overconfidence

> **Status (August 2026):** Archived research draft. The theoretical derivations and reference code are retained, but the frozen numerical artifacts were generated under an earlier price-impact implementation and are not a verified replication package for the current manuscript.

This repository contains:
- `paper/`: LaTeX sources for the archived draft.
- `code/`: Reference Python simulation and artifact-generation code.
- `paper_artifacts/`: Frozen legacy figures, tables, and run-level outputs that are not verified against the current stock-flow implementation.
- `paper.pdf`: Archived compiled draft retained for provenance, not as a current result or verified replication target.

## Reference-code quickstart

The commands below run the current reference code. They do not reproduce or validate the frozen numerical artifacts shipped with the archived draft.

From a shell:

```bash
cd code
python -m venv .venv
# activate the venv:
# - Windows PowerShell: .venv\Scripts\Activate.ps1
# - macOS/Linux:       source .venv/bin/activate
pip install -e .
python -m scripts.build_paper_artifacts --help
python -m scripts.build_paper_artifacts --config configs/paper_baseline.yaml --mode baseline_regimes --seeds 50
python -m scripts.estimate_moment_match --help
```

Artifacts are written to `paper_artifacts/` by default.

## Build the archived draft

The LaTeX sources expect the legacy `paper_artifacts/` directory one level above `paper/`. A successful compile does not reconcile those artifacts with the current reference code.
If you have a LaTeX distribution installed, you can compile from `paper/` (example):

```bash
cd paper
pdflatex ieee_main.tex
bibtex ieee_main
pdflatex ieee_main.tex
pdflatex ieee_main.tex
```
