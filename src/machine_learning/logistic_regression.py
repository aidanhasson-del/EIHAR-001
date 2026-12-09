# Logistic Regression is a classification algorithm

    # The model is going to receive six numerical features and predict only one of four activity classes
        # 0 - Absent person
        # 1 - Standing
        # 2 - Sitting
        # 3 - Walking


from src.data.preprocessing import prepare_data
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

MODEL = LogisticRegression

def fit_model(X_train_scaled, y_train):
    '''
    Fit and train the initial Logistic Regression model
    '''
    logistic_reg_model = MODEL(random_state=0).fit(X_train_scaled, y_train)

    return logistic_reg_model

def predict_value(fitted_model, X_input):
    '''
    Predict values with Valuation dataset
    '''

    #Predict class labels from val set
    y_val_pred = fitted_model.predict(X_input)

    return y_val_pred

def evaluate_model(y_true, y_pred):
    '''
    Evaluate Model Accuracy
    '''
    score = accuracy_score(y_true, y_pred)

    return score


if __name__ == "__main__":
    X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test, scaler = prepare_data()
    fitted_model = fit_model(X_train_scaled, y_train)
    
    # Model Inspection check 1
    print("===== MODEL INSPECTION CHECK 1 =====")
    # Learned Weights for each feature and class
    print("Model Coeficiant")
    print(fitted_model.coef_)

    # Learned Bias for each class
    print("Model Intercept")
    print(fitted_model.intercept_)

    # Activity categories the model recognizes
    print("Model Classes")
    print(fitted_model.classes_)

    # Number of optimization iterations performed
    print("Model Iteration")
    print(fitted_model.n_iter_)

    # Generate Predictions using the validation dataset 
    y_val_pred = predict_value(fitted_model, X_val_scaled)

    # Evaluate Validation Accuracy with accuracy_score
    print("===== MODEL VALUATION ACCURACY =====")
    print(evaluate_model(y_val, y_val_pred))


    # Generate Predictions Using the Training Dataset
    print("ADDITIONAL VALIDATION")
    y_train_pred = predict_value(fitted_model, X_train_scaled)

    # Evaluate Training Accuracy
    print("===== MODEL TRAINING ACCURACY =====")
    print(evaluate_model(y_train, y_train_pred))

    # Confusion Matrix 
    print("=== CONFUSION MATRIX ===")
    conf_matrix = confusion_matrix(y_val, y_val_pred)
    print(conf_matrix)

    # Classification Report 
    print("=== CLASSIFICATION REPORT ===")
    target_names = ['Absent', 'Standing', 'Sitting', 'Walking']
    labels = [0, 1, 2, 3]
    print(classification_report(y_val, y_val_pred, labels=labels, target_names=target_names))


    # FINAL TESTING 
    print("===== FINAL TESTING LOGISTIC REGRESSION =====")
    test_pred = predict_value(fitted_model, X_test_scaled)
    
    final_test = evaluate_model(y_test, test_pred)
    print(final_test)

# Notes on Logistic Regression 

    # Model valuation predicted at a 90.67% Accuracy 
        # However its accuracy on standing vs sitting is 86.84% and 83.78% 
        # Sitting is the hardest thing for the model to predict
