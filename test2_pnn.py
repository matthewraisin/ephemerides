import torch
import torch.nn as nn
import numpy as np

# --- 1. Coordinate Transformation Logic ---
def latlon_to_unit_vector(lat_rad, lon_rad):
    """Encodes periodic lat/lon as continuous 3D XYZ unit vectors."""
    x = torch.cos(lat_rad) * torch.cos(lon_rad)
    y = torch.cos(lat_rad) * torch.sin(lon_rad)
    z = torch.sin(lat_rad)
    return torch.stack([x, y, z], dim=-1)

# --- 2. Siren Architecture Components ---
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

class SolarSirenNet(nn.Module):
    def __init__(self, hidden_features=256, hidden_layers=3):
        super().__init__()
        self.net = []
        self.net.append(SineLayer(6, hidden_features, is_first=True)) # 6 inputs: 3 (Obs) + 3 (Subsolar)
        for _ in range(hidden_layers):
            self.net.append(SineLayer(hidden_features, hidden_features))
        self.final_linear = nn.Linear(hidden_features, 4) # Output: Zenith, Azimuth, Solar Angle, Irradiance
        self.net = nn.Sequential(*self.net)

    def forward(self, obs_latlon, sub_latlon):
        # Transform to XYZ unit vectors before feeding to the network
        obs_vec = latlon_to_unit_vector(obs_latlon[:, 0], obs_latlon[:, 1])
        sub_vec = latlon_to_unit_vector(sub_latlon[:, 0], sub_latlon[:, 1])
        x = torch.cat([obs_vec, sub_vec], dim=-1)
        
        features = self.net(x)
        return self.final_linear(features)

# --- 3. Physics-Informed Loss Function ---
class SolarPhysicsLoss(nn.Module):
    def __init__(self, lambda_physics=0.1):
        super().__init__()
        self.lambda_physics = lambda_physics
        self.mse = nn.MSELoss()

    def forward(self, predictions, targets, obs_latlon, sub_latlon):
        # Data Loss: Mean Squared Error on all outputs
        data_loss = self.mse(predictions, targets)

        # Physics Residual: Enforce cos(Zenith) = sin(phi_o)sin(phi_s) + cos(phi_o)cos(phi_s)cos(d_lambda)
        pred_zenith = predictions[:, 0]
        obs_phi, sub_phi = obs_latlon[:, 0], sub_latlon[:, 0]
        d_lambda = sub_latlon[:, 1] - obs_latlon[:, 1]

        theoretical_cos_z = (torch.sin(obs_phi) * torch.sin(sub_phi) + 
                             torch.cos(obs_phi) * torch.cos(sub_phi) * torch.cos(d_lambda))
        
        physics_residual = self.mse(torch.cos(pred_zenith), theoretical_cos_z)

        return data_loss + (self.lambda_physics * physics_residual)

# --- 4. Training Simulation ---
if __name__ == "__main__":
    # Initialize Model and Loss
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SolarSirenNet().to(device)
    criterion = SolarPhysicsLoss(lambda_physics=0.05)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # Dummy Batch (Radians)
    # obs_latlon: [Lat, Lon], sub_latlon: [Lat, Lon]
    obs_batch = torch.tensor([[-0.59, 2.63], [0.89, -1.22]], dtype=torch.float32).to(device)
    sub_batch = torch.tensor([[0.01, 0.05], [0.22, -0.10]], dtype=torch.float32).to(device)
    
    # Dummy targets: [Zenith, Azimuth, Angle, Irradiance]
    target_batch = torch.randn(2, 4).to(device)

    # Training Step
    optimizer.zero_grad()
    outputs = model(obs_batch, sub_batch)
    loss = criterion(outputs, target_batch, obs_batch, sub_batch)
    loss.backward()
    optimizer.step()

    print(f"Model: {model}")
    print(f"Loss: {loss.item():.4f}")
    print(f"Predicted outputs (Zenith, Azimuth, Angle, Irradiance):\n{outputs}")
