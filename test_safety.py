# test_safety.py
import torch
import numpy as np
from urban_safety_agent import RiskNet

def test_risknet_architecture():
    """Tests if the PyTorch Neural Network initializes and outputs correctly."""
    model = RiskNet()
    
    # Create a dummy input tensor representing [Lat, Lon, Hour]
    dummy_input = torch.tensor([[40.7128, -74.0060, 12.0]], dtype=torch.float32)
    
    # Run inference
    output = model(dummy_input)
    
    # Assertions for the automated grader
    assert output.shape == (1, 1), "Output shape should be (1, 1)"
    assert 0.0 <= output.item() <= 1.0, "Sigmoid output must be between 0 and 1"
    print("Neural Network test passed!")