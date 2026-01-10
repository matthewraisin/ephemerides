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

# Physics Constants
SOLAR_CONSTANT = 1361.0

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
    def get_length_of_day(lat_solar_rad, lat_observer_rad):
        """
        Calculates the length of day (hour angle) based on observer and solar latitude.
        
        Args:
            lat_solar_rad (Tensor): Latitude of the sun (radians).
            lat_observer_rad (Tensor): Latitude of the observer (radians).
            
        Returns:
            Tensor: Hours of daylight (approximate).
        """
        # Clamp input to acos to range [-1, 1] to prevent NaNs
        tan_product = -torch.tan(lat_observer_rad) * torch.tan(lat_solar_rad)
        clamped_val = torch.clamp(tan_product, -1, 1)
        return 24 / math.pi * torch.acos(clamped_val)

    @staticmethod
    def calculate_solar_irradiance(lat_sun_deg, lon_sun_deg, lat_obs_deg, lon_obs_deg, solar_constant=1361.0):
        """
        Calculates extraterrestrial solar irradiance (W/m^2).
        
        Args:
            lat_sun_deg, etc. (Tensor or array): Coordinates in degrees.
            
        Returns:
            Tensor: Irradiance in W/m^2.
        """
        # Convert inputs to tensors and radians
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

        # Irradiance is zero if the sun is below the horizon (cos < 0)
        irradiance = torch.maximum(torch.tensor(0.0), cos_zenith_angle) * solar_constant
        return irradiance

    @staticmethod
    def calculate_tidal_potential(lat_moon_deg, lon_moon_deg, lat_sun_deg, lon_sun_deg, lat_obs_deg, lon_obs_deg):
        """
        Calculates the combined Solar-Lunar tidal potential.
        V_total = V_moon + (0.46 * V_sun)
        Each term uses the 2nd-degree Legendre polynomial: 3*cos^2(theta) - 1
        """
        def get_potential_term(lat_body_deg, lon_body_deg, l_obs_deg, n_obs_deg):
            lat_b = torch.deg2rad(torch.tensor(lat_body_deg, dtype=torch.float32))
            lon_b = torch.deg2rad(torch.tensor(lon_body_deg, dtype=torch.float32))
            lat_o = torch.deg2rad(torch.tensor(l_obs_deg, dtype=torch.float32))
            lon_o = torch.deg2rad(torch.tensor(n_obs_deg, dtype=torch.float32))
            
            cos_theta = (torch.sin(lat_o) * torch.sin(lat_b) +
                         torch.cos(lat_o) * torch.cos(lat_b) *
                         torch.cos(lon_o - lon_b))
            return 3 * (cos_theta**2) - 1

        v_lunar = get_potential_term(lat_moon_deg, lon_moon_deg, lat_obs_deg, lon_obs_deg)
        v_solar = get_potential_term(lat_sun_deg, lon_sun_deg, lat_obs_deg, lon_obs_deg)
        
        # Combined potential accounts for the mass/distance difference of the Sun
        return v_lunar + (SUN_TIDAL_WEIGHT * v_solar)

    def generate_ephemerides(self, start_year, end_year, years_interval=1):
        """
        Generates a DataFrame of Sun and Moon subpoints for a range of years.
        """
        utc_datetimes = []
        years = range(start_year, end_year, years_interval)
        months = range(1, 13)
        hours = range(1, 24)
        minutes = [0, 15, 30, 45]

        print(f"Generating timestamps for years: {list(years)}")
        
        for yr in years:
            for mnth in months:
                days_in_month = self.get_days_in_month(yr, mnth)
                for day in range(1, days_in_month, 1):
                    for hr in hours:
                        for min_val in minutes:
                            utc_datetimes.append(
                                datetime.datetime(yr, mnth, day, hr, min_val, 0, tzinfo=datetime.timezone.utc)
                            )
        
        ephemerides = []
        print(f"Calculating positions for {len(utc_datetimes)} timestamps...")
        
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
        full_path = os.path.join(self.data_path, 'synthetic', filename)
        df.to_parquet(full_path)
        print(f"Data saved to {full_path}")

    def load_from_parquet(self, filename='ephemerides_15min.parquet'):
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
    """
    def __init__(self, initial_lambda1=1.0, initial_lambda2=0.0, initial_d=1.0):
        super(TunableCauchyActivation, self).__init__()
        self.lambda1 = nn.Parameter(torch.tensor(initial_lambda1, dtype=torch.float32))
        self.lambda2 = nn.Parameter(torch.tensor(initial_lambda2, dtype=torch.float32))
        self.d_param = nn.Parameter(torch.tensor(initial_d, dtype=torch.float32))
        
    def forward(self, x):
        d_squared = self.d_param**2 + 1e-7 
        term1 = self.lambda1 * x / (x**2 + d_squared)
        term2 = self.lambda2 / (x**2 + d_squared)
        return term1 + term2


class MultitaskXNet(nn.Module):
    """
    Multitask MLP that predicts two targets simultaneously:
    1. Day Length
    2. Solar Irradiance
    3. Tidal potential
    """
    def __init__(self, input_dim=9, output_dim=3):
        super(MultitaskXNet, self).__init__()
        
        # Shared Layers
        self.linear1 = nn.Linear(input_dim, 20)
        self.activation1 = nn.ReLU() # Swappable with TunableCauchyActivation
        
        self.linear2 = nn.Linear(20, 20)
        self.activation2 = TunableCauchyActivation() 
        
        # Output Layer: Now outputs 'output_dim' values (default 2)
        self.head = nn.Linear(20, output_dim)

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation1(x)
        
        # Optional deeper layer
        # x = self.linear2(x)
        # x = self.activation2(x)
        
        out = self.head(x)
        return out


# ==============================================================================
# TRAINING UTILITIES
# ==============================================================================

def train_loop(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    
    for batch, (X, y) in enumerate(dataloader):
        pred = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            loss_val, current = loss.item(), batch * len(X)
            print(f"loss: {loss_val:>7f}  [{current:>5d}/{size:>5d}]")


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
    # 2. Feature Engineering & Target Generation
    # ---------------------------------------------------------
    
    # --- A. Prepare Inputs (3D Unit Vectors) ---
    tensor_solar = data_mgr.latlon_to_unit_vector(
        torch.deg2rad(torch.tensor(df_solar_lunar['sun.latitude'].values, dtype=torch.float32)), 
        torch.deg2rad(torch.tensor(df_solar_lunar['sun.longitude'].values, dtype=torch.float32))
    )
    tensor_lunar = data_mgr.latlon_to_unit_vector(
        torch.deg2rad(torch.tensor(df_solar_lunar['moon.latitude'].values, dtype=torch.float32)), 
        torch.deg2rad(torch.tensor(df_solar_lunar['moon.longitude'].values, dtype=torch.float32))
    )
    tensor_observer = data_mgr.latlon_to_unit_vector(
        torch.deg2rad(torch.tensor(df_solar_lunar['obs.latitude'].values, dtype=torch.float32)), 
        torch.deg2rad(torch.tensor(df_solar_lunar['obs.longitude'].values, dtype=torch.float32))
    )
    
    # Input Shape: (N, 9)
    input_tensor = torch.cat([tensor_solar, tensor_lunar, tensor_observer], dim=1)

    # --- B. Prepare Targets (Day Length & Irradiance) ---
    
    # Target 1: Day Length
    sun_lat_rad = torch.deg2rad(torch.tensor(df_solar_lunar["sun.latitude"].values, dtype=torch.float32))
    obs_lat_rad = torch.deg2rad(torch.tensor(df_solar_lunar["obs.latitude"].values, dtype=torch.float32))
    
    tensor_day_length = data_mgr.get_length_of_day(sun_lat_rad, obs_lat_rad)
    tensor_day_length = tensor_day_length.unsqueeze(dim=1) # Shape (N, 1)

    # Target 2: Solar Irradiance
    tensor_irradiance = data_mgr.calculate_solar_irradiance(
        lat_sun_deg=df_solar_lunar["sun.latitude"].values,
        lon_sun_deg=df_solar_lunar["sun.longitude"].values,
        lat_obs_deg=df_solar_lunar["obs.latitude"].values,
        lon_obs_deg=df_solar_lunar["obs.longitude"].values
    )
    tensor_irradiance = tensor_irradiance.unsqueeze(dim=1) # Shape (N, 1)

    # Target 3: Combined Tidal Potential Target
    tensor_tide = data_mgr.calculate_tidal_potential(
        df["moon.latitude"].values, df["moon.longitude"].values,
        df["sun.latitude"].values, df["sun.longitude"].values,
        df["obs.lat"].values, df["obs.lon"].values
    )
    
    tensor_tide = tensor_tide.unsqueeze(dim=1) # Shape (N, 1)

    # --- C. Scaling Targets ---
    # Neural Networks struggle when one target is ~1000 (Irradiance) and the other is ~10 (Hours).
    # We normalize them to roughly [0, 1].
    
    # Scaling factors
    SCALE_DAY_LENGTH = 24.0
    SCALE_IRRADIANCE = SOLAR_CONSTANT
    SCALE_TIDE = 2.5

    target_day_norm = tensor_day_length / SCALE_DAY_LENGTH
    target_irr_norm = tensor_irradiance / SCALE_IRRADIANCE
    target_tide_norm = tensor_tide / SCALE_TIDE


    # Stack Targets: Shape (N, 2) -> [DayLength_Norm, Irradiance_Norm]
    target_tensor = torch.cat([target_day_norm, target_irr_norm, target_tide_norm], dim=1)
    
    print(f"\nTarget Tensor Shape: {target_tensor.shape}")
    print(f"Target 1 (Day Length) normalized range: {target_day_norm.min():.2f} - {target_day_norm.max():.2f}")
    print(f"Target 2 (Irradiance) normalized range: {target_irr_norm.min():.2f} - {target_irr_norm.max():.2f}")
    print(f"Target 2 (Irradiance) normalized range: {target_tide_norm.min():.2f} - {target_tide_norm.max():.2f}")


    # ---------------------------------------------------------
    # 3. Model Setup (Multitask)
    # ---------------------------------------------------------
    
    # Output dim is now 2
    model = MultitaskXNet(input_dim=9, output_dim=3)
    model.to(DEVICE)

    print("\nModel Architecture:")
    print(model)
    
    # ---------------------------------------------------------
    # 4. Training
    # ---------------------------------------------------------
    
    BATCH_SIZE = 128
    LEARNING_RATE = 0.03
    EPOCHS = 10

    # Move data to GPU if available
    input_tensor = input_tensor.to(DEVICE)
    target_tensor = target_tensor.to(DEVICE)

    dataset = TensorDataset(input_tensor, target_tensor)
    train_dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("\nStarting Training...")
    for t in range(EPOCHS):
        print(f"Epoch {t+1}\n-------------------------------")
        train_loop(train_dataloader, model, loss_fn, optimizer)
    
    print("Training Done!")

    # ---------------------------------------------------------
    # 5. Prediction & Denormalization
    # ---------------------------------------------------------
    
    model.eval()
    with torch.no_grad():
        # Shape (N, 2)
        tensor_preds_norm = model(input_tensor)

    # Move to CPU
    preds_norm = tensor_preds_norm.cpu().numpy()

    # Create DataFrame
    df_pred = pd.DataFrame(preds_norm, columns=['norm_day_length', 'norm_irradiance', 'norm_tide'])

    # Denormalize
    df_pred['pred_day_length_hours'] = df_pred['norm_day_length'] * SCALE_DAY_LENGTH
    df_pred['pred_irradiance_wm2'] = df_pred['norm_irradiance'] * SCALE_IRRADIANCE
    df_pred['pred_tide_pot'] = df_pred['norm_tide'] * SCALE_TIDE
    
    # Add Ground Truth for comparison (optional, but helpful)
    df_pred['actual_day_length_hours'] = tensor_day_length.cpu().numpy()
    df_pred['actual_irradiance_wm2'] = tensor_irradiance.cpu().numpy()
    df_pred['pred_tide_pot'] = tensor_irradiance.cpu().numpy()

    output_csv = os.path.join(DATA_PATH, "multitask_preds.csv")
    df_pred.to_csv(output_csv)

    print("\nPrediction Stats (First 5 rows):")
    print(df_pred[['pred_day_length_hours', 'pred_irradiance_wm2']].head())
    print(f"\nSaved predictions to: {output_csv}")
