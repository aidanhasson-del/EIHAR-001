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
    with specialized data type. 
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
    5. Return Accuracy Percentage
    '''

    # Switch to eval mode
    model.eval()

    with torch.no_grad():
        no_grad_logits = model(features)

        preds = torch.argmax(no_grad_logits, dim=-1)

        # Compare Preds against Targets using element wise equality
        mask = (preds == targets)

        # Count total correct predictions and total predictions 
        total_correct = torch.sum(mask)
        total_preds = mask.numel()

        percentage_correct = (total_correct / total_preds) * 100

        return percentage_correct.item()

class ActivityClassifier(nn.Module):
    def __init__(self, in_features, hidden_size1, hidden_size2, out_features):
        super().__init__()
        # First Hidden Layer
        self.layer1 = nn.Linear(in_features, hidden_size1)
        # Second Hidden Layer
        self.layer2 = nn.Linear(hidden_size1, hidden_size2)
        # Output Layer
        self.layer3 = nn.Linear(hidden_size2, out_features)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = self.layer3(x)

        return x

if __name__ == "__main__":
    X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test, scaler = prepare_data()

    # Set Random Seed
    torch.manual_seed(42)

    # Convert Feature Matrixes
    X_train_data = data_to_tensor(X_train_scaled, torch.float32)
    X_val_data = data_to_tensor(X_val_scaled, torch.float32)
    X_test_data = data_to_tensor(X_test_scaled, torch.float32)

    # Convert Target Vectors 
    y_train_data = data_to_tensor(y_train, torch.long)
    y_val_data = data_to_tensor(y_val, torch.long)
    y_test_data = data_to_tensor(y_test, torch.long)

    # Initialize Model 
    model = ActivityClassifier(in_features=6, hidden_size1=16, hidden_size2=8, out_features=4)

    # Initialize Criterion
    criterion = nn.CrossEntropyLoss()

    # Initialzie Optimizer 
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    # Define Epochs
    num_epochs = 5000

    # Will Store Lowest Observed Validation Loss
    best_val_loss = float('inf')

    # Number of Consecutive Evaluations without improvement allowed 
    patience = 3

    # Counts evaluations without improvement
    counter = 0

    # Records Best Peforming Epoch
    best_epoch = 0 

    # Initialize Best Model State 
    best_model_state = None


    for epoch in range(num_epochs):
        # Clear Gradients
        optimizer.zero_grad()

        # Perform Forward Pass on Train Data
        logits = model(X_train_data)
        
        # Calculate Loss for Training
        loss = criterion(logits, y_train_data)

        # Backpropagation
        loss.backward()

        # Update Parameters
        optimizer.step()

        # Print Loss Every 100 epochs
        if (epoch + 1) % 100 == 0: 
            model.eval()

            # Disable Gradient Tracking
            with torch.no_grad():
                # Validation Forward Pass
                val_no_grad_logits = model(X_val_data)
                # Validation Loss
                val_loss = criterion(val_no_grad_logits, y_val_data)

                # Conditional Logic for Early Stopping 
                if val_loss.item() < best_val_loss:
                    best_val_loss = val_loss.item()
                    best_epoch = epoch + 1
                    counter = 0
                    # Save the best model
                    torch.save(model.state_dict(), "best_model.pt")
                else:
                    counter += 1

                # Validation Accuracy
                val_accuracy = evaluate_model(model, X_val_data, y_val_data)
                # Training Accuracy
                train_accuracy = evaluate_model(model, X_train_data, y_train_data)
                # Training Loss 
                train_logits = model(X_train_data)
                train_loss = criterion(train_logits, y_train_data)

            # Print Metrics for No Gradient 
            print("=== NO GRADIENT RESULTS VAL AND TRAINING ===")
            print(f"Val Loss {epoch + 1} epochs: {val_loss}")
            print(f"Val Eval {epoch + 1} epochs: {val_accuracy}")
            print(f"Training Accuracy {epoch + 1} epochs: {train_accuracy}")
            print(f"Training Loss {epoch + 1} epochs: {train_loss}")

            model.train()

            if counter >= patience: 
                print("Early Training Stop Has Been Triggered.")
                print(f"Epoch Value: {epoch + 1}")
                print(f"Best Recored Epoch: {best_epoch}. Best Validation Loss: {best_val_loss}")
                break



    # Evaluation 

    # Load The Best Saved Model State
    best_model_state = torch.load("best_model.pt", weights_only=True)

    # Restore the parameters
    model.load_state_dict(best_model_state)

    # Switch the Evaluation Mode
    model.eval()

    # Training Data
    print("=== TRAINING DATA EVAL ===")
    training_eval = evaluate_model(model, X_train_data, y_train_data)
    print(training_eval)

    # Validation Data
    print("=== VALIDATION DATA EVAL ===")
    val_eval = evaluate_model(model, X_val_data, y_val_data)
    print(val_eval)

    # FINAL TEST Adam Model 
    print("===== FINAL TEST ADAM MODEL =====")
    final_test = evaluate_model(model, X_test_data, y_test_data)
    print(final_test)