import torch
import torch.nn as nn
import numpy as np

# 1. Coordinate Transformation Helper
def latlon_to_unit_vector(lat_rad, lon_rad):
    """Converts latitude/longitude (radians) to 3D XYZ unit vector."""
    x = torch.cos(lat_rad) * torch.cos(lon_rad)
    y = torch.cos(lat_rad) * torch.sin(lon_rad)
    z = torch.sin(lat_rad)
    return torch.stack([x, y, z], dim=-1)

# 2. Siren Layer (Sine Activation)
class SineLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features, 1 / self.in_features)
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / self.omega_0, 
                                            np.sqrt(6 / self.in_features) / self.omega_0)

    def forward(self, input):
        return torch.sin(self.omega_0 * self.linear(input))

# 3. Siren Architecture
class SolarSiren(nn.Module):
    def __init__(self, hidden_features=256, hidden_layers=3):
        super().__init__()
        # Input: 6 features (XYZ observer + XYZ subsolar point)
        self.net = []
        self.net.append(SineLayer(6, hidden_features, is_first=True))

        for _ in range(hidden_layers):
            self.net.append(SineLayer(hidden_features, hidden_features))

        # Output: 4 features (Zenith, Azimuth, Solar Angle, Irradiance)
        self.final_linear = nn.Linear(hidden_features, 4)
        self.net = nn.Sequential(*self.net)

    def forward(self, observer_latlon, subsolar_latlon):
        # Convert inputs to 3D unit vectors
        obs_vec = latlon_to_unit_vector(observer_latlon[:, 0], observer_latlon[:, 1])
        sub_vec = latlon_to_unit_vector(subsolar_latlon[:, 0], subsolar_latlon[:, 1])
        
        # Concatenate into a 6D input vector
        x = torch.cat([obs_vec, sub_vec], dim=-1)
        
        # Pass through the network
        features = self.net(x)
        return self.final_linear(features)

# Example Usage
if __name__ == "__main__":
    # Sample Data (Batch size 1: Observer at Sydney, Subsolar at Equator/Prime Meridian)
    # Coordinates in Radians
    obs = torch.tensor([[-0.591, 2.639]]) # Sydney (~ -33.8 lat, 151.2 lon)
    sub = torch.tensor([[0.0, 0.0]])      # Equator
    
    model = SolarSiren()
    predictions = model(obs, sub)
    
    print(f"Model: \n{model}")
    print("Predicted Solar Vector (Zenith, Azimuth, Angle, Irradiance):")
    print(predictions)
