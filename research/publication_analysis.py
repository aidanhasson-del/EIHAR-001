"""Reproduce available final models and write a new, isolated analysis run.

Run from the project root: python -m research.publication_analysis
No existing checkpoint or dataset is written by this script.
"""
import csv
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.data.database import DEFAULT_DATABASE_PATH
from src.data.preprocessing import prepare_data
from src.machine_learning.logistic_regression import fit_model
from src.neural_networks.sgd_model import ActivityClassifier, data_to_tensor

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['Absent', 'Standing', 'Sitting', 'Walking']
REPORTED = {'Logistic regression': [92.29, 90.67, 94.00], 'MLP SGD': [93.00, 90.00, 92.00], 'MLP Adam': [97.71, 88.00, None], 'MLP Adam early stopping': [94.57, 89.33, 92.67]}

def svg_matrix(matrix, title):
    width, offset, size = 580, 170, 82
    cells = []
    maximum = max(int(matrix.max()), 1)
    for i in range(4):
        for j in range(4):
            x, y = offset + size*j, 100 + size*i
            intensity = int(245 - 160 * int(matrix[i,j])/maximum)
            cells.append(f'<rect x="{x}" y="{y}" width="{size}" height="{size}" fill="rgb({intensity},{intensity},245)" stroke="white"/><text x="{x+41}" y="{y+48}" text-anchor="middle">{matrix[i,j]}</text>')
    labels = ''.join(f'<text x="{offset+size*i+41}" y="90" text-anchor="middle">{name}</text><text x="{offset-10}" y="{148+size*i}" text-anchor="end">{name}</text>' for i, name in enumerate(NAMES))
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="470" font-family="sans-serif" font-size="14"><text x="290" y="30" text-anchor="middle" font-size="19">{title}</text><text x="334" y="57" text-anchor="middle">Predicted</text><text x="18" y="260" transform="rotate(-90 18 260)" text-anchor="middle">Actual</text>{labels}{"".join(cells)}</svg>'

def line_chart(history):
    # Accuracy histories are measured during the reproduced SGD training run.
    points = lambda key: ' '.join(f'{70 + row["epoch"] / 5000 * 620:.1f},{350-row[key]*2.8:.1f}' for row in history)
    lines = ''.join(f'<line x1="70" y1="{350-i*28}" x2="690" y2="{350-i*28}" stroke="#ddd"/><text x="60" y="{355-i*28}" text-anchor="end">{i*10}</text>' for i in range(11))
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="750" height="410" font-family="sans-serif" font-size="13"><text x="375" y="25" text-anchor="middle" font-size="19">Reproduced SGD learning curves: accuracy</text>{lines}<polyline fill="none" stroke="#2563eb" stroke-width="2" points="{points("train_accuracy")}"/><polyline fill="none" stroke="#d97706" stroke-width="2" points="{points("validation_accuracy")}"/><text x="70" y="385">Epoch 0</text><text x="645" y="385">5000</text><text x="120" y="50" fill="#2563eb">Training</text><text x="220" y="50" fill="#d97706">Validation</text><text x="17" y="210" transform="rotate(-90 17 210)">Accuracy (%)</text></svg>'

def comparison_chart():
    items = list(REPORTED.items()); bars = []
    for i, (name, values) in enumerate(items):
        y = 70 + i*70
        bars.append(f'<text x="220" y="{y+17}" text-anchor="end">{name}</text>')
        for j, (value, color) in enumerate(zip(values, ['#2563eb','#d97706','#15803d'])):
            if value is not None:
                bars.append(f'<rect x="230" y="{y+j*16}" width="{value*3.5}" height="12" fill="{color}"/><text x="{235+value*3.5}" y="{y+10+j*16}" font-size="11">{value:.2f}%</text>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="670" height="390" font-family="sans-serif" font-size="13"><text x="335" y="25" text-anchor="middle" font-size="18">User-reported accuracy</text><text x="230" y="375" fill="#2563eb">Train</text><text x="290" y="375" fill="#d97706">Validation</text><text x="380" y="375" fill="#15803d">Test (Adam unavailable)</text>{"".join(bars)}</svg>'

def main():
    # mkdir(exist_ok=False) prevents overwriting a previous analysis.
    out = ROOT / 'research' / 'analysis_runs' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True, exist_ok=False)
    Xtr, Xval, Xtest, ytr, yval, ytest, _ = prepare_data()
    logistic = fit_model(Xtr, ytr)
    predictions = {'logistic_regression': logistic.predict(Xtest)}
    xt = data_to_tensor(Xtr, torch.float32); xv = data_to_tensor(Xval, torch.float32); xe = data_to_tensor(Xtest, torch.float32)
    yt = data_to_tensor(ytr, torch.long); yv = data_to_tensor(yval, torch.long)
    torch.manual_seed(42)
    model = ActivityClassifier(6, 16, 8, 4)
    criterion = torch.nn.CrossEntropyLoss(); optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    history = []
    for epoch in range(1, 5001):
        optimizer.zero_grad(); loss = criterion(model(xt), yt); loss.backward(); optimizer.step()
        if epoch % 100 == 0:
            with torch.no_grad():
                train_logits, val_logits = model(xt), model(xv)
                history.append({'epoch': epoch, 'train_loss': criterion(train_logits, yt).item(), 'validation_loss': criterion(val_logits, yv).item(), 'train_accuracy': (train_logits.argmax(1) == yt).float().mean().item()*100, 'validation_accuracy': (val_logits.argmax(1) == yv).float().mean().item()*100})
    with torch.no_grad(): predictions['mlp_sgd_retrained'] = model(xe).argmax(1).numpy()
    checkpoint = ActivityClassifier(6, 16, 8, 4)
    checkpoint.load_state_dict(torch.load(ROOT / 'models' / 'published_early_stopping.pt', map_location='cpu', weights_only=True)); checkpoint.eval()
    with torch.no_grad(): predictions['mlp_adam_early_stopping_checkpoint'] = checkpoint(xe).argmax(1).numpy()
    results = {}
    for name, pred in predictions.items():
        matrix = confusion_matrix(ytest, pred, labels=[0,1,2,3])
        report = classification_report(ytest, pred, labels=[0,1,2,3], target_names=NAMES, output_dict=True, zero_division=0)
        results[name] = {'test_accuracy': accuracy_score(ytest, pred), 'confusion_matrix': matrix.tolist(), 'classification_report': report}
        (out / f'{name}_confusion.svg').write_text(svg_matrix(matrix, name.replace('_',' ')), encoding='utf-8')
        (out / f'{name}_classification_report.txt').write_text(classification_report(ytest, pred, labels=[0,1,2,3], target_names=NAMES, zero_division=0), encoding='utf-8')
    with (out / 'sgd_learning_history.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys()); writer.writeheader(); writer.writerows(history)
    (out / 'sgd_learning_curves.svg').write_text(line_chart(history), encoding='utf-8')
    (out / 'reported_accuracy_comparison.svg').write_text(comparison_chart(), encoding='utf-8')
    metadata = {'database': 'data/environmental.db', 'checkpoint': 'models/published_early_stopping.pt', 'train_rows': len(ytr), 'validation_rows': len(yval), 'test_rows': len(ytest), 'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__, 'torch': torch.__version__, 'reported_accuracy_percent': REPORTED, 'results': results, 'provenance': 'Logistic regression and SGD retrained with existing settings; Adam early stopping loaded from existing checkpoint. SGD history is from this reproduction, not the historical run.'}
    (out / 'results.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Output:', out)
    for name, result in results.items(): print(name, 'test accuracy:', result['test_accuracy'])

if __name__ == '__main__': main()
