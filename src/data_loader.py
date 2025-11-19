import os
import requests
import pandas as pd
from io import StringIO

# Constants
DATA_DIR = "data"
IBTRACS_URL = "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r00/access/csv/ibtracs.ALL.list.v04r00.csv"
RAW_DATA_FILE = os.path.join(DATA_DIR, "ibtracs.ALL.list.v04r00.csv")

def download_data():
    """Downloads the IBTrACS dataset if it doesn't exist."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    
    if os.path.exists(RAW_DATA_FILE):
        print(f"Data already exists at {RAW_DATA_FILE}")
        return

    print(f"Downloading data from {IBTRACS_URL}...")
    try:
        response = requests.get(IBTRACS_URL, stream=True)
        response.raise_for_status()
        
        with open(RAW_DATA_FILE, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print("Download complete.")
    except Exception as e:
        print(f"Error downloading data: {e}")

def load_and_clean_data():
    """Loads the raw CSV, cleans it, and returns a DataFrame."""
    if not os.path.exists(RAW_DATA_FILE):
        download_data()

    print("Loading data...")
    # The first row is the header, the second row is units (which we skip)
    df = pd.read_csv(RAW_DATA_FILE, header=0, skiprows=[1], low_memory=False)
    
    # Filter for relevant columns
    # SID: Storm ID, NAME: Name, ISO_TIME: Time, LAT: Latitude, LON: Longitude
    # USA_WIND: Max sustained wind (knots), USA_PRES: Min central pressure (mb)
    cols = ['SID', 'NAME', 'ISO_TIME', 'LAT', 'LON', 'USA_WIND', 'USA_PRES']
    df = df[cols].copy()
    
    # Convert time to datetime
    df['ISO_TIME'] = pd.to_datetime(df['ISO_TIME'])
    
    # Handle missing values (IBTrACS uses -9999 or similar for missing)
    # We will replace typical missing markers with NaN
    df.replace([-9999, -999, ' '], pd.NA, inplace=True)
    
    # Convert numeric columns
    for col in ['LAT', 'LON', 'USA_WIND', 'USA_PRES']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
    # Drop rows where essential track data is missing
    df.dropna(subset=['LAT', 'LON', 'ISO_TIME'], inplace=True)
    
    print(f"Data loaded. Shape: {df.shape}")
    return df

if __name__ == "__main__":
    df = load_and_clean_data()
    print(df.head())
    processed_file = os.path.join(DATA_DIR, "processed_ibtracs.csv")
    df.to_csv(processed_file, index=False)
    print(f"Processed data saved to {processed_file}")
