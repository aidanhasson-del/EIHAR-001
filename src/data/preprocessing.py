import pandas as pd
import numpy as np
import sqlite3
from src.data.database import DEFAULT_DATABASE_PATH
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def prepare_data():
    with sqlite3.connect(DEFAULT_DATABASE_PATH) as conn:
        df = pd.read_sql_query("SELECT * FROM observations", conn)

    # Used to verify first five rows of raw dataset
    #print(df.head())

    #Activity Class Description
    activity_class = df["activity_label"].value_counts()

    #Input 0 for missing values in DF and count missing values to verify
    df = df.fillna(value=0)
    missing_counts = df.isna().sum()


    # Create X variable containing feature columns, create y variable containg target column
    X = df[['person_present', 'distance', 'movement_intensity', 'body_orientation', 'body_height', 'speaking']]
    y = df['activity_label']

    # Split data set 15% for test set
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

    #Split remaing 85%
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=(150/850), random_state=42, stratify=y_temp)

    # Initialize the scale 
    scaler = StandardScaler()

    # Fit Training Data and Transform it
    X_train_scaled = scaler.fit_transform(X_train)

    # Transform the validation set using training parameters
    X_test_scaled = scaler.transform(X_test)
    X_val_scaled = scaler.transform(X_val)

    return X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test, scaler



#if __name__ == "__main__": 
    #print(prepare_data())

    




