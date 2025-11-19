import numpy as np
import os
import joblib
import tensorflow as tf
from .schemas import CyclonePoint

# Load artifacts
MODEL_PATH = os.path.join("models", "track_model.keras")
SCALER_PATH = os.path.join("data", "scaler.pkl")

class Predictor:
    def __init__(self):
        self.model = None
        self.scaler = None
        
    def load(self):
        if os.path.exists(MODEL_PATH):
            self.model = tf.keras.models.load_model(MODEL_PATH)
            print("Model loaded.")
        else:
            print("Model not found. Waiting for training to complete.")
            
        if os.path.exists(SCALER_PATH):
            self.scaler = joblib.load(SCALER_PATH)
            print("Scaler loaded.")
        else:
            print("Scaler not found.")

    def predict(self, sequence: list[CyclonePoint], steps=5):
        if not self.model or not self.scaler:
            self.load()
            if not self.model or not self.scaler:
                raise Exception("Model or Scaler not ready.")

        # Prepare input
        # Convert input list to array
        data = [[p.lat, p.lon, p.wind, p.pressure] for p in sequence]
        data = np.array(data)
        
        # Scale
        scaled_data = self.scaler.transform(data)
        
        # Reshape for LSTM (1, seq_len, features)
        input_seq = scaled_data.reshape(1, len(scaled_data), 4)
        
        predictions = []
        current_seq = input_seq
        
        for _ in range(steps):
            # Predict next step
            pred = self.model.predict(current_seq, verbose=0) # Output: (1, 2) -> lat, lon
            
            # We need to append this prediction to the sequence to predict the next one
            # But we also need wind/pressure for the next input. 
            # For now, we'll assume wind/pressure stay constant or use a separate model.
            # Let's just repeat the last wind/pressure.
            last_wind_pres = current_seq[0, -1, 2:] # (2,)
            
            next_step_scaled = np.concatenate([pred[0], last_wind_pres]) # (4,)
            
            # Update sequence: remove first, add new
            new_seq = np.append(current_seq[0, 1:], [next_step_scaled], axis=0)
            current_seq = new_seq.reshape(1, len(new_seq), 4)
            
            # Inverse transform to get actual lat/lon
            # We need to inverse transform the whole feature set (4 dims)
            # Create a dummy array with the predicted lat/lon and last wind/pres
            dummy_scaled = np.array([next_step_scaled])
            inverse_pred = self.scaler.inverse_transform(dummy_scaled)[0]
            
            predictions.append(CyclonePoint(
                lat=inverse_pred[0],
                lon=inverse_pred[1],
                wind=inverse_pred[2],
                pressure=inverse_pred[3]
            ))
            
        return predictions

predictor = Predictor()
