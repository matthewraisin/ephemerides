import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, time, d_model)
        """
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)



class TimeSeriesTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        n_heads: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        forecast_horizon: int = 24,
    ):
        super().__init__()

        # Project real-valued inputs into model space
        self.input_projection = nn.Linear(input_dim, d_model)

        self.positional_encoding = PositionalEncoding(d_model, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # Regression head (direct multi-step forecast)
        self.regression_head = nn.Linear(d_model, forecast_horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, time, features)
        returns: (batch, forecast_horizon)
        """

        # 1. Project to model dimension
        x = self.input_projection(x)  # (batch, time, d_model)

        # 2. Add positional encoding
        x = self.positional_encoding(x)

        # 3. Transformer encoder
        encoded = self.encoder(x)  # (batch, time, d_model)

        # 4. Pool last time step (other pooling strategies are possible)
        last_hidden = encoded[:, -1, :]  # (batch, d_model)

        # 5. Regress to future values
        forecast = self.regression_head(last_hidden)

        return forecast

batch_size = 32
context_length = 168     # e.g. one week hourly
num_features = 10        # demand, temp, solar phase, day length, lat, lon, calendar
forecast_horizon = 24    # next 24 hours

model = TimeSeriesTransformer(
    input_dim=num_features,
    d_model=128,
    n_heads=8,
    num_layers=4,
    forecast_horizon=forecast_horizon,
)

x = torch.randn(batch_size, context_length, num_features)
y_pred = model(x)

print(y_pred.shape)