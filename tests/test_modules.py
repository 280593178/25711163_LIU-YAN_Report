import torch
import pytest
from model.simple_net import SimpleNet
from data.mnist_data import MNISTData

def test_model_output_shape():
    """Test if the model produces correct output shape [batch_size, 10]"""
    # 1. Initialize model
    model = SimpleNet(hidden_dim=32)
    
    # 2. Create a dummy input tensor (batch_size=4, 1 channel, 28x28 image)
    dummy_input = torch.randn(4, 1, 28, 28)
    
    # 3. Forward pass
    output = model(dummy_input)
    
    # 4. Check shape: Expect [4, 10] because we have 10 classes (digits 0-9)
    assert output.shape == (4, 10)

def test_data_module_setup():
    """Test if DataModule sets up correctly"""
    # 1. Initialize DataModule with a small batch size
    dm = MNISTData(batch_size=4)
    
    # 2. Run setup (this might download data if not present)
    dm.setup()
    
    # 3. Check if datasets are created
    assert dm.mnist_train is not None
    assert dm.mnist_val is not None
    assert dm.mnist_test is not None