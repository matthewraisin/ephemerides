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

DATA_PATH = 'C:/Users/matth/Qsync/Education/PhD/Source/datasets/'
LAT_CBR = -35.3079
LON_CBR = 149.124
SOLAR_CONSTANT = 1361.0

# The Sun's tidal force is approximately 46% as strong as the Moon's
SUN_TIDAL_WEIGHT = 0.4604 

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# ==============================================================================
# CLASS: DATA MANAGEMENT & PHYSICS GENERATION
# ==============================================================================

class SolarLunarDataManager:
    """
    Handles generation of Sun/Moon positions and physics-based targets:
    1. Day Length
    2. Solar Irradiance
    3. Combined Solar-Lunar Tidal Potential
    """

    def __init__(self, data_path):
        self.data_path = data_path
        os.makedirs(os.path.join(self.data_path, 'synthetic'), exist_ok=True)
        self.ts = load.timescale()
        self.planets = load('de421.bsp')
        self.earth, self.sun, self.moon = self.planets['earth'], self.planets['sun'], self.planets['moon']

    @staticmethod
    def latlon_to_unit_vector(lat_rad, lon_rad):
        x = torch.cos(lat_rad) * torch.cos(lon_rad)
        y = torch.cos(lat_rad) * torch.sin(lon_rad)
        z = torch.sin(lat_rad)
        return torch.stack([x, y, z], dim=-1)

    @staticmethod
    def get_length_of_day(lat_solar_rad, lat_observer_rad):
        tan_product = -torch.tan(lat_observer_rad) * torch.tan(lat_solar_rad)
        return 24 / math.pi * torch.acos(torch.clamp(tan_product, -1, 1))

    @staticmethod
    def calculate_solar_irradiance(lat_sun_deg, lon_sun_deg, lat_obs_deg, lon_obs_deg, solar_constant=1361.0):
        lat_sun_rad = torch.deg2rad(torch.tensor(lat_sun_deg, dtype=torch.float32))
        lon_sun_rad = torch.deg2rad(torch.tensor(lon_sun_deg, dtype=torch.float32))
        lat_obs_rad = torch.deg2rad(torch.tensor(lat_obs_deg, dtype=torch.float32))
        lon_obs_rad = torch.deg2rad(torch.tensor(lon_obs_deg, dtype=torch.float32))

        cos_zenith = (torch.sin(lat_obs_rad) * torch.sin(lat_sun_rad) +
                      torch.cos(lat_obs_rad) * torch.cos(lat_sun_rad) *
                      torch.cos(lon_obs_rad - lon_sun_rad))
        return torch.maximum(torch.tensor(0.0), cos_zenith) * solar_constant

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

    def load_from_parquet(self, filename='ephemerides_15min.parquet'):
        full_path = os.path.join(self.data_path, 'synthetic', filename)
        return pd.read_parquet(full_path)

# ==============================================================================
# NEURAL NETWORK & TRAINING
# ==============================================================================

class MultitaskXNet(nn.Module):
    def __init__(self, input_dim=9, output_dim=3):
        super(MultitaskXNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim)
        )
    def forward(self, x): return self.net(x)

def train_loop(dataloader, model, loss_fn, optimizer):
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        pred = model(X)
        loss = loss_fn(pred, y)
        optimizer.zero_grad(); loss.backward(); optimizer.step()

# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == "__main__":
    data_mgr = SolarLunarDataManager(DATA_PATH)
    df = data_mgr.load_from_parquet()
    df["obs.lat"], df["obs.lon"] = LAT_CBR, LON_CBR

    # Prepare Inputs
    t_sun = data_mgr.latlon_to_unit_vector(torch.deg2rad(torch.tensor(df['sun.latitude'].values)), torch.deg2rad(torch.tensor(df['sun.longitude'].values)))
    t_moon = data_mgr.latlon_to_unit_vector(torch.deg2rad(torch.tensor(df['moon.latitude'].values)), torch.deg2rad(torch.tensor(df['moon.longitude'].values)))
    t_obs = data_mgr.latlon_to_unit_vector(torch.deg2rad(torch.tensor(df['obs.lat'].values)), torch.deg2rad(torch.tensor(df['obs.lon'].values)))
    input_tensor = torch.cat([t_sun, t_moon, t_obs], dim=1).float().to(DEVICE)

    # Prepare Targets
    target_day = data_mgr.get_length_of_day(torch.deg2rad(torch.tensor(df["sun.latitude"].values)), torch.deg2rad(torch.tensor(df["obs.lat"].values))).unsqueeze(1)
    target_irr = data_mgr.calculate_solar_irradiance(df["sun.latitude"].values, df["sun.longitude"].values, df["obs.lat"].values, df["obs.lon"].values).unsqueeze(1)
    
    # Combined Tidal Potential Target
    target_tide = data_mgr.calculate_tidal_potential(
        df["moon.latitude"].values, df["moon.longitude"].values,
        df["sun.latitude"].values, df["sun.longitude"].values,
        df["obs.lat"].values, df["obs.lon"].values
    ).unsqueeze(1)

    # Normalized Target Tensor
    target_tensor = torch.cat([target_day/24.0, target_irr/SOLAR_CONSTANT, target_tide/2.5], dim=1).float().to(DEVICE)

    # Model, Optimizer, DataLoader
    model = MultitaskXNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loader = DataLoader(TensorDataset(input_tensor, target_tensor), batch_size=128, shuffle=True)

    print("Training Multitask Model (Day Length, Irradiance, Combined Tidal Potential)...")
    for epoch in range(50):
        train_loop(loader, model, nn.MSELoss(), optimizer)
        if epoch % 10 == 0: print(f"Epoch {epoch} complete.")

    print("Training finished. The model now accounts for Solar interference in tidal cycles.")