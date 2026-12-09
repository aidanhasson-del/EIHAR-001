import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from src.data.preprocessing import prepare_data
import numpy as np
import pandas as pd


def data_to_tensor(data, dtype):
    '''
    Convert Numerical data into Pytorch tensor
    with specified data type.
    '''
    if isinstance(data, (pd.Series, pd.DataFrame)):
        data = data.to_numpy()

    return torch.tensor(data, dtype=dtype)

def evaluate_model(model, features, targets):
    '''
    1. Switch to evaluation mode
    2. Disable Gradient Tracking 
    3. Generate Predictions 
    4. Calculate Accuracy
    5. Return accuracy percentage
    '''

    #Swith to eval mode
    model.eval()

    with torch.no_grad():
        no_grad_logits = model(features)

        preds = torch.argmax(no_grad_logits, dim=-1)

        # Compare preds against targets using element wise equality 
        mask = (preds == targets)

        # Count total correct predictions and total predictions 
        total_correct = torch.sum(mask)
        total_preds = mask.numel()

        percentage_correct = (total_correct / total_preds) * 100

        return percentage_correct.item()

class ActivityClassifier(nn.Module):
    def __init__(self, in_features, hidden_size1, hidden_size2, out_features):
        super().__init__()
        #First Hidden Layer
        self.layer1 = nn.Linear(in_features, hidden_size1)
        #Second Hidden Layer
        self.layer2 = nn.Linear(hidden_size1, hidden_size2)
        #Output Layer
        self.layer3 = nn.Linear(hidden_size2, out_features)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = self.layer3(x)
        return x
                   
if __name__ == "__main__":
    X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test, scaler = prepare_data()

    # Set random seed
    torch.manual_seed(42)

    # Convert Feature Matrices
    X_train_data = data_to_tensor(X_train_scaled, torch.float32)
    X_val_data = data_to_tensor(X_val_scaled, torch.float32)
    X_test_data = data_to_tensor(X_test_scaled, torch.float32)
    
    # Convert Target Vectors
    y_train_data = data_to_tensor(y_train, torch.long)
    y_val_data = data_to_tensor(y_val, torch.long)
    y_test_data = data_to_tensor(y_test, torch.long)

    # Initialize model
    model = ActivityClassifier(in_features=6, hidden_size1=16, hidden_size2=8, out_features=4)

    # Initialize criterion
    criterion = nn.CrossEntropyLoss()

    # Initialize Optimizer
    optimizer = optim.SGD(
        model.parameters(),
        lr=0.01
    )

    # Define Epochs 
    num_epochs = 5000

    for epoch in range(num_epochs):
        # Clear Gradients
        optimizer.zero_grad()

        # Perform Forward Pass
        logits = model(X_train_data)

        # Calculate Loss
        loss = criterion(logits, y_train_data)

        # Backpropagation
        loss.backward()

        # Update Parameters
        optimizer.step()

        # Print Loss Every 500 epochs
        if (epoch + 1) % 500 == 0:
            print(f"Epoch {epoch + 1} | Loss: {loss.item()}")

    # Evaluation 
    #Training data 
    print("=== TRAINING DATA EVAL ===")
    training_eval = evaluate_model(model, X_train_data, y_train_data)
    print(training_eval)
    # Validation data
    print("=== VALIDATION DATA EVAL ===")
    val_eval = evaluate_model(model, X_val_data, y_val_data)
    print(val_eval)


    # FINAL TEST 
    print("===== FINAL TEST SGD MODEL =====")
    final_test = evaluate_model(model, X_test_data, y_test_data)
    print(final_test)