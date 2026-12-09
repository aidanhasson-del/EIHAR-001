# Reproducibility

From the repository root, create a virtual environment and install the pinned packages:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m research.publication_analysis
```

The representative analysis used Python 3.14.5, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1 and PyTorch 2.15.0+cpu. `requirements.txt` records package versions; platform-specific builds and transitive dependencies may differ. Historical runs did not record their complete environment.

The included database is used directly. Analysis creates a fresh run directory, refits logistic regression and SGD with the original settings, and loads `models/published_early_stopping.pt`. The SGD learning history is from the reproduction, not a recovered historical log. Complete historical Adam learning curves are unavailable.

The checkpoint does not identify its source dataset, scaler, training software, or history. Matching accuracy does not establish provenance. The unchanged original Adam script saves to `best_model.pt` in its current working directory. The published checkpoint has a different path so running that script from the repository root does not overwrite it. Do not direct its output at the published checkpoint.
