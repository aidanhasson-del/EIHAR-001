# Environmental Intelligence and Human Activity Recognition

![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.15-ee4c2c?logo=pytorch&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-f7931e?logo=scikitlearn&logoColor=white) ![SQLite](https://img.shields.io/badge/SQLite-003b57?logo=sqlite&logoColor=white)

EIHAR-001 explores activity classification from synthetic environmental observations. It compares a logistic regression baseline with a multilayer perceptron (MLP) trained with stochastic gradient descent (SGD) and Adam. The objectives are to compare accuracy, examine generalization and early stopping, and establish a reproducible starting point for sensor-based research.

## Dataset and preprocessing

The dataset contains 1,000 independent synthetic observations, balanced across absent, standing, sitting, and walking. The six input features are presence, distance, movement intensity, orientation, body height, and speaking; `activity_label` is the target. See the [data dictionary](data/DATA_DICTIONARY.md).

Missing values are filled with zero. Stratified splitting with seed 42 produces 70% training (700 rows), 15% validation (150), and 15% testing (150). A standard scaler is fitted only on the training set and applied to all splits. The observations are not a temporal movement sequence.

## Neural network architecture

```mermaid
flowchart LR
    A["Input: 6 features"] --> B["Dense: 16 units"] --> C["ReLU"]
    C --> D["Dense: 8 units"] --> E["ReLU"] --> F["Output: 4 logits"]
```

| Layer | Weights | Biases | Total |
|---|---:|---:|---:|
| 6 → 16 | 96 | 16 | 112 |
| 16 → 8 | 128 | 8 | 136 |
| 8 → 4 | 32 | 4 | 36 |
| **Total** | **256** | **28** | **284** |

## Experimental configuration

Logistic regression uses scikit-learn's `LogisticRegression(random_state=0)` with other defaults. The MLP uses cross-entropy loss, full-batch training, and PyTorch seed 42.

| Experiment | Configuration |
|---|---|
| SGD | Learning rate 0.01; 5,000 epochs. |
| Adam | Learning rate 0.01; historical run without early stopping; no final checkpoint or test result is available. |
| Adam + early stopping | Learning rate 0.01; up to 5,000 epochs; validation loss checked every 100 epochs; patience of three checks; best saved weights restored. The reported run stopped at epoch 500 and restored epoch 200. |

The published checkpoint's training history and provenance are not independently documented, so its connection to the reported stopping epochs cannot be verified from the checkpoint itself.

## Historical results

These historical reported figures are distinct from the reproduced analysis below.

| Model                       | Training | Validation | Testing       |
| --------------------------- | -------- | ---------- | ------------- |
| Logistic Regression         | 92.29%   | 90.67%     | 94.00%        |
| MLP — SGD                   | 93.00%   | 90.00%     | 92.00%        |
| MLP — Adam                  | 97.71%   | 88.00%     | Not evaluated |
| MLP — Adam + Early Stopping | 94.57%   | 89.33%     | 92.67%        |

![Historical model accuracy comparison](research/analysis_runs/representative/reported_accuracy_comparison.svg)

Training-minus-validation gaps are 1.62 percentage points for logistic regression, 3.00 for SGD, 9.71 for Adam, and 5.24 for Adam with early stopping. These are descriptive comparisons from individual runs, not estimates of uncertainty or evidence of statistical superiority.

Logistic regression achieved the highest observed test accuracy. Differences among evaluated models amount to only a few observations out of 150. Adam's larger training–validation gap suggests overfitting in the historical run; the early-stopping result has a smaller gap. A neural network advantage on more complex real-world data remains an untested hypothesis.

### Learning curves

These SGD curves come from the representative reproduction, not a recovered historical training log.

![Reproduced SGD learning curves](research/analysis_runs/representative/sgd_learning_curves.svg)

### Confusion matrices

The representative analysis retrained logistic regression and SGD and evaluated the existing early-stopping checkpoint. Rows are actual classes and columns are predicted classes.

![Logistic regression confusion matrix](research/analysis_runs/representative/logistic_regression_confusion.svg)

![Retrained SGD confusion matrix](research/analysis_runs/representative/mlp_sgd_retrained_confusion.svg)

![Early-stopping checkpoint confusion matrix](research/analysis_runs/representative/mlp_adam_early_stopping_checkpoint_confusion.svg)

## Installation and quick start

Run from the repository root. The representative environment used Python 3.14.5; install Python 3.14 and ensure it is available on your PATH.

**Windows PowerShell**

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m research.publication_analysis
```

**macOS and Linux**

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m research.publication_analysis
```

The analysis reads the included SQLite database and `models/published_early_stopping.pt`, then writes reports and visualizations to a new timestamped directory. See [reproducibility instructions](research/REPRODUCIBILITY.md). Platform-specific builds and transitive dependencies may differ.

## Reproducibility verification

The recorded verification found that all three infrastructure tests passed, all 1,000 synthetic observations matched the seeded generator, and the CSV and SQLite datasets matched. The representative analysis reproduced all three reported test accuracies: 94.00% for logistic regression, 92.00% for SGD, and 92.67% for the early-stopping checkpoint. The first two models were retrained; the third was loaded from the checkpoint. The [representative results](research/analysis_runs/representative/results.json) include confusion matrices and classification reports.

The representative environment recorded Python 3.14.5, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, and PyTorch 2.15.0+cpu. Matching results do not establish checkpoint provenance or independently reconstruct historical training.

## Repository structure

```text
data/                        SQLite database, synthetic CSV, and data dictionary
models/                      Published early-stopping checkpoint
research/                    Reproduction script, instructions, and analysis runs
src/data/                    Database, generator, and preprocessing
src/machine_learning/        Logistic regression baseline
src/neural_networks/         SGD and Adam implementations
tests/                       Data infrastructure tests
requirements.txt             Pinned direct dependencies
LICENSE                      License text
```

## Technology stack

Python provides the analysis environment; NumPy and pandas handle numerical data; scikit-learn supplies preprocessing, logistic regression, and metrics; PyTorch implements the neural network; and SQLite stores synthetic observations.

## Limitations and future research

Synthetic distributions are assumptions and do not establish real-world sensor performance. Presence makes the absent class especially easy to identify. Person and environmental diversity, sensor noise, occlusion, and temporal dependence are absent. The checkpoint's source dataset, scaler, training environment, and history are incompletely documented. No statistical significance test or superiority claim is made.

Future work could investigate real sensor data, diverse populations and environments, temporal sequences, presence-feature ablation, uncertainty, and repeated independent evaluations.

## Author

Aidan Hasson

## License

An [MIT license](LICENSE) is present in this repository.
