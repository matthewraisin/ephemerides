import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

import numpy as np
import pandas as pd
import math
import datetime
import calendar
import os

# Skyfield imports for astronomical calculations
from skyfield.api import load, wgs84

# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================

# File paths
DATA_PATH = 'C:/Users/matth/Qsync/Education/PhD/Source/datasets/'
SYNTHETIC_DIR = os.path.join(DATA_PATH, 'synthetic')

# Observer Coordinates (Canberra)
LAT_CBR = -35.3079
LON_CBR = 149.124

# Device configuration
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
else:
    DEVICE = torch.device("cpu")
    print("No GPU available, using CPU.")


# ==============================================================================
# CLASS: DATA MANAGEMENT & PHYSICS GENERATION
# ==============================================================================

class SolarLunarDataManager:
    """
    Handles the generation of astronomical data (Sun/Moon positions),
    physics-based feature engineering (irradiance, day length),
    and file I/O operations.
    """

    def __init__(self, data_path):
        """
        Initialize the manager and load planetary ephemeris data.
        
        Args:
            data_path (str): Base directory for saving/loading datasets.
        """
        self.data_path = data_path
        
        # Ensure output directory exists
        os.makedirs(os.path.join(self.data_path, 'synthetic'), exist_ok=True)

        # Load JPL ephemeris DE421 (1900-2050). 
        # Downloads on first run, uses cache subsequently.
        print("Loading planetary ephemeris data...")
        self.ts = load.timescale()
        self.planets = load('de421.bsp')
        self.earth = self.planets['earth']
        self.sun = self.planets['sun']
        self.moon = self.planets['moon']

    @staticmethod
    def get_days_in_month(year, month):
        """Returns the number of days in a specific month and year."""
        return calendar.monthrange(year, month)[1]

    @staticmethod
    def latlon_to_unit_vector(lat_rad, lon_rad):
        """
        Encodes periodic lat/lon (radians) as continuous 3D XYZ unit vectors.
        
        Args:
            lat_rad (Tensor): Latitude in radians.
            lon_rad (Tensor): Longitude in radians.
            
        Returns:
            Tensor: Stacked XYZ coordinates (Batch, 3).
        """
        x = torch.cos(lat_rad) * torch.cos(lon_rad)
        y = torch.cos(lat_rad) * torch.sin(lon_rad)
        z = torch.sin(lat_rad)
        return torch.stack([x, y, z], dim=-1)

    @staticmethod
    def get_length_of_day(lat_solar, lat_observer):
        """
        Calculates the length of day (hour angle) based on observer and solar latitude.
        
        Args:
            lat_solar (Tensor): Latitude of the sun (radians).
            lat_observer (Tensor): Latitude of the observer (radians).
            
        Returns:
            Tensor: Hours of daylight (approximate).
        """
        # Clamp input to acos to range [-1, 1] to prevent NaNs due to floating point errors
        tan_product = -torch.tan(lat_observer) * torch.tan(lat_solar)
        clamped_val = torch.clamp(tan_product, -1, 1)
        return 24 / math.pi * torch.acos(clamped_val)

    @staticmethod
    def calculate_solar_irradiance(lat_sun_deg, lon_sun_deg, lat_obs_deg, lon_obs_deg, solar_constant=1361.0):
        """
        Calculates extraterrestrial solar irradiance (W/m^2).
        """
        # Convert to tensors and radians
        lat_sun_rad = torch.deg2rad(torch.tensor(lat_sun_deg, dtype=torch.float32))
        lon_sun_rad = torch.deg2rad(torch.tensor(lon_sun_deg, dtype=torch.float32))
        lat_obs_rad = torch.deg2rad(torch.tensor(lat_obs_deg, dtype=torch.float32))
        lon_obs_rad = torch.deg2rad(torch.tensor(lon_obs_deg, dtype=torch.float32))

        # Spherical Law of Cosines for Zenith Angle
        cos_zenith_angle = (
            torch.sin(lat_obs_rad) * torch.sin(lat_sun_rad) +
            torch.cos(lat_obs_rad) * torch.cos(lat_sun_rad) *
            torch.cos(lon_obs_rad - lon_sun_rad)
        )

        # Max(0, cos) handles night time (negative cosine)
        irradiance = torch.maximum(torch.tensor(0.0), cos_zenith_angle) * solar_constant
        return irradiance

    def generate_ephemerides(self, start_year, end_year, years_interval=1):
        """
        Generates a DataFrame of Sun and Moon subpoints for a range of years.
        
        Returns:
            pd.DataFrame: Contains timestamp, sun lat/lon, moon lat/lon.
        """
        utc_datetimes = []
        years = range(start_year, end_year, years_interval)
        months = range(1, 13)
        hours = range(1, 24)
        minutes = [0, 15, 30, 45]

        print(f"Generating timestamps for years: {list(years)}")
        
        # 1. Create list of timestamps
        for yr in years:
            for mnth in months:
                days_in_month = self.get_days_in_month(yr, mnth)
                for day in range(1, days_in_month, 1):
                    for hr in hours:
                        for min_val in minutes:
                            utc_datetimes.append(
                                datetime.datetime(yr, mnth, day, hr, min_val, 0, tzinfo=datetime.timezone.utc)
                            )
        
        # 2. Calculate positions
        ephemerides = []
        print(f"Calculating positions for {len(utc_datetimes)} timestamps...")
        
        # Note: In production, batching this loop might be faster, 
        # but Skyfield is generally efficient with time arrays if refactored.
        # Keeping loop for now to match original logic structure.
        for utc_dt in utc_datetimes:
            t = self.ts.from_datetime(utc_dt)
            
            # Sun position (Apparent)
            sun_pos = self.earth.at(t).observe(self.sun).apparent()
            sun_sub = wgs84.subpoint(sun_pos)
            
            # Moon position (Apparent)
            moon_pos = self.earth.at(t).observe(self.moon).apparent()
            moon_sub = wgs84.subpoint(moon_pos)

            ephemerides.append({
                "timestamp": utc_dt.isoformat(),
                "sun.latitude": sun_sub.latitude.degrees,
                "sun.longitude": sun_sub.longitude.degrees,
                "moon.latitude": moon_sub.latitude.degrees,
                "moon.longitude": moon_sub.longitude.degrees
            })
            
        return pd.DataFrame(ephemerides)

    def save_to_parquet(self, df, filename='ephemerides_15min.parquet'):
        """Saves DataFrame to Parquet format."""
        full_path = os.path.join(self.data_path, 'synthetic', filename)
        df.to_parquet(full_path)
        print(f"Data saved to {full_path}")

    def load_from_parquet(self, filename='ephemerides_15min.parquet'):
        """Loads DataFrame from Parquet format."""
        full_path = os.path.join(self.data_path, 'synthetic', filename)
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"File not found: {full_path}")
        print(f"Loading data from {full_path}")
        return pd.read_parquet(full_path)


# ==============================================================================
# NEURAL NETWORK COMPONENTS
# ==============================================================================

class TunableCauchyActivation(nn.Module):
    """
    A tunable Cauchy activation function (arXiv:2409.19221).
    f(x) = (lambda1 * x) / (x^2 + d^2) + lambda2 / (x^2 + d^2)
    """
    def __init__(self, initial_lambda1=1.0, initial_lambda2=0.0, initial_d=1.0):
        super(TunableCauchyActivation, self).__init__()
        self.lambda1 = nn.Parameter(torch.tensor(initial_lambda1, dtype=torch.float32))
        self.lambda2 = nn.Parameter(torch.tensor(initial_lambda2, dtype=torch.float32))
        self.d_param = nn.Parameter(torch.tensor(initial_d, dtype=torch.float32))
        
    def forward(self, x):
        # Add epsilon for numerical stability to prevent division by zero
        d_squared = self.d_param**2 + 1e-7 
        
        term1 = self.lambda1 * x / (x**2 + d_squared)
        term2 = self.lambda2 / (x**2 + d_squared)
        
        return term1 + term2


class SimpleXNet(nn.Module):
    """
    Simple MLP using Tunable Cauchy Activation (or ReLU based on flags).
    """
    def __init__(self, input_dim=9):
        super(SimpleXNet, self).__init__()
        self.linear1 = nn.Linear(input_dim, 20)
        
        # Toggle between activations here
        # self.activation1 = TunableCauchyActivation() 
        self.activation1 = nn.ReLU()
        
        self.linear2 = nn.Linear(20, 20)
        self.activation2 = TunableCauchyActivation() # Example of mixed activation usage
        
        self.linear3 = nn.Linear(20, 1)

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation1(x)
        # Optional intermediate layers
        # x = self.linear2(x)
        # x = self.activation2(x)
        x = self.linear3(x)
        return x


# ==============================================================================
# TRAINING UTILITIES
# ==============================================================================

def train_loop(dataloader, model, loss_fn, optimizer):
    """
    Standard PyTorch training loop for one epoch.
    """
    size = len(dataloader.dataset)
    model.train() # Set model to training mode
    
    for batch, (X, y) in enumerate(dataloader):
        # Compute prediction and loss
        pred = model(X)
        loss = loss_fn(pred, y)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            loss_val, current = loss.item(), batch * len(X)
            print(f"loss: {loss_val:>7f}  [{current:>5d}/{size:>5d}]")


def test_loop(dataloader, model, loss_fn):
    """
    Standard PyTorch evaluation loop.
    """
    model.eval() # Set model to eval mode
    num_batches = len(dataloader)
    test_loss = 0

    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            
    test_loss /= num_batches
    print(f"Test Error: \n Avg loss: {test_loss:>8f} \n")


# ==============================================================================
# MAIN EXECUTION FLOW
# ==============================================================================

if __name__ == "__main__":
    
    # ---------------------------------------------------------
    # 1. Data Generation / Loading
    # ---------------------------------------------------------
    data_mgr = SolarLunarDataManager(DATA_PATH)
    
    # Toggle this to Generate vs Load
    GENERATE_NEW_DATA = False

    if GENERATE_NEW_DATA:
        df_solar_lunar = data_mgr.generate_ephemerides(start_year=2018, end_year=2025)
        data_mgr.save_to_parquet(df_solar_lunar)
    else:
        df_solar_lunar = data_mgr.load_from_parquet()

    # Append Observer Location
    df_solar_lunar["obs.latitude"] = LAT_CBR
    df_solar_lunar["obs.longitude"] = LON_CBR
    
    print("\nData loaded. Sample:")
    print(df_solar_lunar.head())

    # ---------------------------------------------------------
    # 2. Feature Engineering & Tensor Preparation
    # ---------------------------------------------------------
    
    # A. Calculate Target: Length of Day (Hour Angle)
    # Convert degrees to radians for math
    sun_lat_rad = torch.deg2rad(torch.tensor(df_solar_lunar["sun.latitude"].values, dtype=torch.float32))
    obs_lat_rad = torch.deg2rad(torch.tensor(df_solar_lunar["obs.latitude"].values, dtype=torch.float32))

    tensor_day_length = data_mgr.get_length_of_day(sun_lat_rad, obs_lat_rad)
    tensor_day_length = tensor_day_length.unsqueeze(dim=1) # Shape (N, 1)

    print(f"\nDay Length Stats:")
    print(f"Shortest: {torch.min(tensor_day_length):.4f} hrs")
    print(f"Longest:  {torch.max(tensor_day_length):.4f} hrs")
    print(f"Average:  {torch.mean(tensor_day_length):.4f} hrs")

    # B. Calculate Input Features: Unit Vectors
    # Sun Unit Vector
    tensor_solar = data_mgr.latlon_to_unit_vector(
        torch.deg2rad(torch.tensor(df_solar_lunar['sun.latitude'].values, dtype=torch.float32)), 
        torch.deg2rad(torch.tensor(df_solar_lunar['sun.longitude'].values, dtype=torch.float32))
    )

    # Moon Unit Vector
    tensor_lunar = data_mgr.latlon_to_unit_vector(
        torch.deg2rad(torch.tensor(df_solar_lunar['moon.latitude'].values, dtype=torch.float32)), 
        torch.deg2rad(torch.tensor(df_solar_lunar['moon.longitude'].values, dtype=torch.float32))
    )

    # Observer Unit Vector
    tensor_observer = data_mgr.latlon_to_unit_vector(
        torch.deg2rad(torch.tensor(df_solar_lunar['obs.latitude'].values, dtype=torch.float32)), 
        torch.deg2rad(torch.tensor(df_solar_lunar['obs.longitude'].values, dtype=torch.float32))
    )

    # Concatenate inputs: Shape (N, 9) -> [Sun_x, Sun_y, Sun_z, Moon_x, ...]
    input_tensor = torch.cat([tensor_solar, tensor_lunar, tensor_observer], dim=1)

    print(f"\nInput Tensor Shape: {input_tensor.shape}")

    # ---------------------------------------------------------
    # 3. Model Setup
    # ---------------------------------------------------------
    
    model = SimpleXNet(input_dim=9)
    model.to(DEVICE)

    print("\nModel Architecture:")
    print(model)
    
    # ---------------------------------------------------------
    # 4. Training
    # ---------------------------------------------------------
    
    BATCH_SIZE = 128
    LEARNING_RATE = 0.03
    EPOCHS = 100

    # Move data to GPU if available
    input_tensor = input_tensor.to(DEVICE)
    tensor_day_length = tensor_day_length.to(DEVICE)

    dataset = TensorDataset(input_tensor, tensor_day_length)
    train_dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("\nStarting Training...")
    for t in range(EPOCHS):
        print(f"Epoch {t+1}\n-------------------------------")
        train_loop(train_dataloader, model, loss_fn, optimizer)
    
    print("Training Done!")

    # ---------------------------------------------------------
    # 5. Prediction & Saving Results
    # ---------------------------------------------------------
    
    model.eval()
    with torch.no_grad():
        tensor_preds = model(input_tensor)

    # Convert back to CPU/Numpy for saving
    numpy_preds = tensor_preds.cpu().numpy()
    
    df_pred = pd.DataFrame(numpy_preds, columns=['pred_solar_hours'])
    output_csv = os.path.join(DATA_PATH, "pred.csv")
    df_pred.to_csv(output_csv)

    print("\nPrediction Stats:")
    print(f"Mean: {df_pred['pred_solar_hours'].mean():.4f}")
    print(f"Min:  {df_pred['pred_solar_hours'].min():.4f}")
    print(f"Max:  {df_pred['pred_solar_hours'].max():.4f}")
    print(f"Saved predictions to: {output_csv}")