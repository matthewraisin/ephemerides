import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

import numpy as np
import pandas as pd
import math


import datetime
from skyfield.api import load, wgs84

import calendar


str_data_path = 'C:/Users/matth/Qsync/Education/PhD/Source/datasets/'


lat_cbr = -35.3079
lon_cbr = 149.124

if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device("cpu")
    print("No GPU available, using CPU.")

def get_length_of_day(lat_solar, lat_observer):
    """Calculates the hour angle (length of day) based on the lat of observer and the lat of the sun
    Would be more accurate to incorporate the equation of time"""
    #return(2 / 15 * math.acos(-math.tan(lat_observer) * math.tan(lat_solar) ))
    #return(24 / math.pi * torch.acos(torch.clamp(-torch.tan(lat_observer) * torch.tan(lat_solar),-1,1 )))
    return(24 / math.pi * torch.acos(torch.clamp(-torch.tan(lat_observer) * torch.tan(lat_solar),-1,1 )))

def get_days_in_month(year, month):
  """
  Returns the number of days in a specific month and year.

  Args:
    year: The year (e.g., 2024).
    month: The month (1-12, e.g., 2 for February).

  Returns:
    The number of days in the given month and year.
  """
  # monthrange returns a tuple (weekday of first day, number of days)
  # We return the second element of the tuple
  return calendar.monthrange(year, month)[1]


def get_subpoints(utc_datetimes):
    """
    Calculates the subsolar and sublunar points (latitude/longitude) 
    for a specific UTC datetime.
    
    Args:
        utc_datetime (datetime.datetime): A timezone-aware UTC datetime object.
        
    Returns:
        dict: A dictionary containing latitude and longitude for Sun and Moon.
    """
    
    # 1. Load the JPL ephemeris DE421 (covers 1900-2050).
    # This will download the file 'de421.bsp' (approx 16MB) to the local 
    # folder on the first run, and use the cached version afterwards.
    ts = load.timescale()
    planets = load('de421.bsp')
    
    earth = planets['earth']
    sun = planets['sun']
    moon = planets['moon']

    ephemerides = []

    for utc_datetime in utc_datetimes:
        # 2. Convert python datetime to Skyfield Time object
        t = ts.from_datetime(utc_datetime)

        # 3. Calculate the Sun's position
        # We use .apparent() to account for light-time delay and aberration,
        # ensuring high precision as seen from the center of the Earth.
        sun_pos = earth.at(t).observe(sun).apparent()
        
        # Calculate the subsolar point on the WGS84 ellipsoid
        sun_subpoint = wgs84.subpoint(sun_pos)
        
        # 4. Calculate the Moon's position
        moon_pos = earth.at(t).observe(moon).apparent()
        
        # Calculate the sublunar point
        moon_subpoint = wgs84.subpoint(moon_pos)

        ephemerides.append({
            "timestamp": utc_datetime.isoformat(),
            "sun": {
                "latitude": sun_subpoint.latitude.degrees,
                "longitude": sun_subpoint.longitude.degrees,
                "formatted": f"{sun_subpoint.latitude.degrees:.4f}, {sun_subpoint.longitude.degrees:.4f}"
            },
            "moon": {
                "latitude": moon_subpoint.latitude.degrees,
                "longitude": moon_subpoint.longitude.degrees,
                "formatted": f"{moon_subpoint.latitude.degrees:.4f}, {moon_subpoint.longitude.degrees:.4f}"
            }
        })
    return(ephemerides)


def calculate_solar_irradiance_pytorch(lat_sun_deg, lon_sun_deg, lat_obs_deg, lon_obs_deg, solar_constant=1361.0):
    """
    Calculates extraterrestrial solar irradiance using the observer and subsolar point coordinates.

    Args:
        lat_sun_deg (float or torch.Tensor): Latitude of the subsolar point (degrees).
        lon_sun_deg (float or torch.Tensor): Longitude of the subsolar point (degrees).
        lat_obs_deg (float or torch.Tensor): Latitude of the observer (degrees).
        lon_obs_deg (float or torch.Tensor): Longitude of the observer (degrees).
        solar_constant (float): The solar constant in W/m^2 (default is 1361.0 W/m^2).

    Returns:
        torch.Tensor: The calculated solar irradiance in W/m^2.
    """
    # Convert all inputs to tensors and radians
    lat_sun_rad = torch.deg2rad(torch.tensor(lat_sun_deg, dtype=torch.float32))
    lon_sun_rad = torch.deg2rad(torch.tensor(lon_sun_deg, dtype=torch.float32))
    lat_obs_rad = torch.deg2rad(torch.tensor(lat_obs_deg, dtype=torch.float32))
    lon_obs_rad = torch.deg2rad(torch.tensor(lon_obs_deg, dtype=torch.float32))

    # Calculate the cosine of the solar zenith angle using the spherical law of cosines
    # cos(theta) = sin(phi_o)sin(phi_s) + cos(phi_o)cos(phi_s)cos(lambda_o - lambda_s)
    cos_zenith_angle = (
        torch.sin(lat_obs_rad) * torch.sin(lat_sun_rad) +
        torch.cos(lat_obs_rad) * torch.cos(lat_sun_rad) *
        torch.cos(lon_obs_rad - lon_sun_rad)
    )

    # Irradiance is zero if the sun is below the horizon (zenith angle > 90 degrees, so cos < 0)
    irradiance = torch.maximum(torch.tensor(0.0), cos_zenith_angle) * solar_constant
    
    return irradiance


def generate_test_data():
    # Example 1: Specific historic date (e.g., Total Solar Eclipse 2024)
    # April 8, 2024, around 18:17 UTC (approximate peak)
    # specific_times.append(datetime.datetime(2024, 4, 8, 18, 17, 0, tzinfo=datetime.timezone.utc))
    specific_times = []
    historic_results = []

    years = [yr for yr in range(2018,2025, 1)]
    months = [mnth for mnth in range(1,12,1)]

    hours = [hr for hr in range(1,24,1)]
    minutes = [min for min in [0,15,30,45]]

    for yr in years:
        print(yr)
        for mnth in months:
            for day in range(1,get_days_in_month(yr, mnth),1):
                for hr in hours:
                    for min in minutes:
                        specific_times.append(datetime.datetime(yr, mnth, day, hr, min, 0, tzinfo=datetime.timezone.utc))


    #for specific_time in specific_times:
    #    #print(f"--- Calculation for Specific Time ({specific_time}) ---")
    #    historic_results.append(get_subpoints(specific_time))

    return(pd.json_normalize(get_subpoints(specific_times)))


#  --- 1 Convert coordinates from degrees to radians
def degrees_to_radians(degrees):
    """
    Converts a single latitude or longitude coordinate from degrees to radians.

    Args:
        degrees (float or int): The coordinate value in degrees.

    Returns:
        float: The coordinate value converted to radians.
    """
    #return math.radians(degrees)
    return torch.deg2rad(degrees)



# --- 2. Coordinate Transformation Logic ---
def latlon_to_unit_vector(lat_rad, lon_rad):
    """Encodes periodic lat/lon as continuous 3D XYZ unit vectors."""
    x = torch.cos(lat_rad) * torch.cos(lon_rad)
    y = torch.cos(lat_rad) * torch.sin(lon_rad)
    z = torch.sin(lat_rad)
    return torch.stack([x, y, z], dim=-1)






class TunableCauchyActivation(nn.Module):
    """
    A tunable Cauchy activation function as proposed in the arXiv paper 
    'Cauchy activation function and XNet' (arXiv:2409.19221).
    """
    def __init__(self, initial_lambda1=1.0, initial_lambda2=0.0, initial_d=1.0):
        super(TunableCauchyActivation, self).__init__()
        # Register parameters as trainable PyTorch parameters
        self.lambda1 = nn.Parameter(torch.tensor(initial_lambda1, dtype=torch.float32))
        self.lambda2 = nn.Parameter(torch.tensor(initial_lambda2, dtype=torch.float32))
        # d_param is kept positive to prevent the denominator from being zero or near-zero
        self.d_param = nn.Parameter(torch.tensor(initial_d, dtype=torch.float32))
        
    def forward(self, x):
        # Ensure d is positive using a softplus or similar if needed, 
        # or handle potential division by zero with a small epsilon.
        # Here, we can clamp or add an epsilon for stability.
        d_squared = self.d_param**2 + 1e-7 # Add epsilon for numerical stability
        
        term1 = self.lambda1 * x / (x**2 + d_squared)
        term2 = self.lambda2 / (x**2 + d_squared)
        
        return term1 + term2

# Example Usage in a simple model:
class SimpleXNet(nn.Module):
    def __init__(self):
        super(SimpleXNet, self).__init__()
        self.linear1 = nn.Linear(9, 20)
        # Use the custom activation function as a layer
        self.activation1 = TunableCauchyActivation() 
        self.activation1 = nn.ReLU()
        self.linear2 = nn.Linear(20, 20)
        self.activation2 = TunableCauchyActivation()        
        self.linear3 = nn.Linear(20, 1)

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation1(x)
        #x = self.linear2(x)
        #x = self.activation2(x)
        x = self.linear3(x)
        return x


def train_loop(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    # Set the model to training mode - important for batch normalization and dropout layers
    # Unnecessary in this situation but added for best practices
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        # Compute prediction and loss
        pred = model(X)
        loss = loss_fn(pred, y)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            loss, current = loss.item(), batch * batch_size + len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")


def test_loop(dataloader, model, loss_fn):
    # Set the model to evaluation mode - important for batch normalization and dropout layers
    # Unnecessary in this situation but added for best practices
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0

    # Evaluating the model with torch.no_grad() ensures that no gradients are computed during test mode
    # also serves to reduce unnecessary gradient computations and memory usage for tensors with requires_grad=True
    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")

# Generate data

#df_solar_lunar = generate_test_data()
#df_solar_lunar.to_parquet(str_data_path + '/synthetic/ephemerides_15min.parquet')

#read data
df_solar_lunar = pd.read_parquet(str_data_path + '/synthetic/ephemerides_15min.parquet')

df_solar_lunar["obs.latitude"] = lat_cbr
df_solar_lunar["obs.longitude"] = lon_cbr
print(df_solar_lunar)


# Calculate Y vales
# a. Day length
tensor_hour_angle = get_length_of_day(torch.tensor(np.radians(df_solar_lunar["sun.latitude"].values))
                                     , torch.tensor(np.radians(df_solar_lunar["obs.latitude"].values)))

tensor_hour_angle = tensor_hour_angle.float()
tensor_hour_angle = tensor_hour_angle.unsqueeze(dim=1)

print(tensor_hour_angle)
print('Shortest day: ', torch.min(tensor_hour_angle))
print('Longest day: ', torch.max(tensor_hour_angle))
print('Average day: ', torch.mean(tensor_hour_angle))

#tensor_hour_angle = tensor_hour_angle - torch.mean(tensor_hour_angle)

# b. Irradiance 
tensor_solar_irradiance = calculate_solar_irradiance_pytorch(lat_obs_deg=torch.tensor(df_solar_lunar["obs.latitude"].values)
                                                             , lon_obs_deg=torch.tensor(df_solar_lunar["obs.longitude"].values)
                                                             , lat_sun_deg=torch.tensor(df_solar_lunar["sun.latitude"].values)
                                                             , lon_sun_deg=torch.tensor(df_solar_lunar["sun.longitude"].values)
                                                             )



tensor_solar = latlon_to_unit_vector(torch.tensor(np.radians(df_solar_lunar['sun.latitude'].values))
                            , torch.tensor(np.radians(df_solar_lunar['sun.longitude'].values)))

tensor_lunar = latlon_to_unit_vector(torch.tensor(np.radians(df_solar_lunar['moon.latitude'].values))
                            , torch.tensor(np.radians(df_solar_lunar['moon.longitude'].values)))

tensor_observer = latlon_to_unit_vector(torch.tensor(np.radians(df_solar_lunar['obs.latitude'].values))
                            , torch.tensor(np.radians(df_solar_lunar['obs.longitude'].values)))



# Instantiate and check trainable parameters
model = SimpleXNet()
model.to(device)
print("Model parameters:")
for name, param in model.named_parameters():
    if param.requires_grad:
        print(f"  {name}, shape: {param.shape}")

print("Model:")
print(model)
# Forward pass example
input_tensor = torch.randn(1, 10) # Batch size 1, 10 features
input_tensor = torch.cat([tensor_solar, tensor_lunar, tensor_observer], dim=1)
input_tensor = input_tensor.float()
print(input_tensor)





#Train the model

batch_size = 128
learning_rate = 0.03

input_tensor = input_tensor.cuda()
tensor_hour_angle = tensor_hour_angle.cuda()
dataset = TensorDataset(input_tensor, tensor_hour_angle)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)


# Create data loaders.
train_dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
#test_dataloader = DataLoader(test_data, batch_size=batch_size)

for X, y in dataset:
    print(f"Shape of X: {X.shape}")
    print(f"Shape of y: {y.shape} {y.dtype}")
    break



loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

epochs = 100
for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train_loop(train_dataloader, model, loss_fn, optimizer)
    #test_loop(test_dataloader, model, loss_fn)
print("Done!")

print(model(input_tensor))


tensor_preds = model(input_tensor)

if tensor_preds.requires_grad:
    numpy_array = tensor_preds.detach().cpu().numpy()
else:
    numpy_array = tensor_preds.cpu().numpy()
    
df_pred = pd.DataFrame(numpy_array, columns=['solar_hours'])
df_pred.to_csv(str_data_path + "pred.csv")

print(df_pred['solar_hours'].mean())
print(df_pred['solar_hours'].min())
print(df_pred['solar_hours'].max())