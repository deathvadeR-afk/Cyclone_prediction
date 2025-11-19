import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib

# Constants
DATA_DIR = "data"
INPUT_FILE = os.path.join(DATA_DIR, "processed_ibtracs.csv")
SEQ_LENGTH = 10  # Number of past time steps to use for prediction
PRED_LENGTH = 5  # Number of future time steps to predict (optional, we'll start with 1)
MIN_TRACK_LENGTH = SEQ_LENGTH + PRED_LENGTH + 5

def create_sequences(data, seq_length, pred_length):
    """Creates sequences for LSTM training."""
    xs, ys = [], []
    for i in range(len(data) - seq_length - pred_length):
        x = data[i:(i + seq_length)]
        y = data[(i + seq_length):(i + seq_length + pred_length)]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def preprocess_data():
    print("Loading processed data...")
    df = pd.read_csv(INPUT_FILE)
    
    # Filter out tracks that are too short
    print("Filtering short tracks...")
    track_lengths = df.groupby('SID').size()
    long_tracks = track_lengths[track_lengths >= MIN_TRACK_LENGTH].index
    df = df[df['SID'].isin(long_tracks)].copy()
    
    print(f"Remaining tracks: {len(long_tracks)}")
    
    # Select features for training
    # We will predict Lat, Lon. Wind and Pressure are features but also targets potentially.
    # For Track prediction: Input (Lat, Lon, Wind, Pres), Output (Lat, Lon)
    feature_cols = ['LAT', 'LON', 'USA_WIND', 'USA_PRES']
    target_cols = ['LAT', 'LON'] # Predicting next position
    
    # Fill remaining NaNs if any (though we dropped them in loader, some might exist or be created)
    df[feature_cols] = df[feature_cols].ffill().bfill()
    
    # Normalize features
    print("Normalizing features...")
    scaler = MinMaxScaler()
    # Fit on all data for now (in production, fit on train only to avoid leakage, but for track bounds it's usually okay)
    # Better practice: Split by SID first, then fit scaler on train SIDs.
    
    # Group by SID
    grouped = df.groupby('SID')
    
    X_all = []
    y_all = []
    
    # We need to scale per track or globally? Globally is better for Lat/Lon to learn absolute positions.
    # But we should split SIDs into train/test first.
    unique_sids = df['SID'].unique()
    train_sids, test_sids = train_test_split(unique_sids, test_size=0.2, random_state=42)
    
    train_df = df[df['SID'].isin(train_sids)].copy()
    test_df = df[df['SID'].isin(test_sids)].copy()
    
    scaler.fit(train_df[feature_cols])
    
    # Save scaler
    joblib.dump(scaler, os.path.join(DATA_DIR, "scaler.pkl"))
    
    def process_group(group_df):
        scaled = scaler.transform(group_df[feature_cols])
        # We only want Lat/Lon for targets, but let's keep indices
        target_indices = [feature_cols.index(col) for col in target_cols]
        
        xs, ys = [], []
        if len(scaled) >= MIN_TRACK_LENGTH:
            # Create sequences
            for i in range(len(scaled) - SEQ_LENGTH):
                x = scaled[i:i+SEQ_LENGTH]
                # Predict the NEXT step (1 step ahead)
                y = scaled[i+SEQ_LENGTH, target_indices] 
                xs.append(x)
                ys.append(y)
        return xs, ys

    print("Creating sequences for Training set...")
    X_train, y_train = [], []
    for sid, group in train_df.groupby('SID'):
        xs, ys = process_group(group)
        X_train.extend(xs)
        y_train.extend(ys)
        
    print("Creating sequences for Test set...")
    X_test, y_test = [], []
    for sid, group in test_df.groupby('SID'):
        xs, ys = process_group(group)
        X_test.extend(xs)
        y_test.extend(ys)
        
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    X_test = np.array(X_test)
    y_test = np.array(y_test)
    
    print(f"Training shape: X={X_train.shape}, y={y_train.shape}")
    print(f"Testing shape: X={X_test.shape}, y={y_test.shape}")
    
    np.save(os.path.join(DATA_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(DATA_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(DATA_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(DATA_DIR, "y_test.npy"), y_test)
    print("Preprocessing complete.")

if __name__ == "__main__":
    preprocess_data()
