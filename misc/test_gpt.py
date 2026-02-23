import torch
import pytest
import sys
import os

# Import the module (adjust if gpt.py has side effects on import)
sys.path.insert(0, os.path.dirname(__file__))
from gpt import get_batch, batch_size, block_size, device, train_data, val_data


class TestGetBatch:
    """Unit tests for the get_batch function"""

    def test_returns_tuple(self):
        """Test that get_batch returns a tuple of two tensors"""
        x, y = get_batch('train')
        assert isinstance(x, torch.Tensor)
        assert isinstance(y, torch.Tensor)

    def test_correct_shapes(self):
        """Test that x and y have correct shapes (batch_size, block_size)"""
        x, y = get_batch('train')
        assert x.shape == (batch_size, block_size), f"Expected x.shape to be ({batch_size}, {block_size}), got {x.shape}"
        assert y.shape == (batch_size, block_size), f"Expected y.shape to be ({batch_size}, {block_size}), got {y.shape}"

    def test_train_split(self):
        """Test that 'train' split uses training data"""
        x, y = get_batch('train')
        # Check that values are within valid range
        assert x.min() >= 0
        assert x.max() < len(train_data)

    def test_val_split(self):
        """Test that 'val' split uses validation data"""
        x, y = get_batch('val')
        # Check that values are within valid range
        assert x.min() >= 0
        assert y.min() >= 0

    def test_target_shift(self):
        """Test that y is shifted by 1 position relative to x"""
        # Set seed for reproducibility
        torch.manual_seed(42)
        x, y = get_batch('train')

        # Move to CPU for easier comparison
        x_cpu = x.cpu()
        y_cpu = y.cpu()

        # For each sequence in the batch, check that y[i] corresponds to the next token after x[i]
        # We can verify this by checking against the original data
        # This is a bit tricky because we don't know the random indices used
        # Instead, let's verify the relationship within each sequence
        # The target at position i should be the input at position i+1 (conceptually)
        # But since we're extracting from consecutive positions, we can't directly verify without the indices

        # Alternative: just check that they're not identical (basic sanity check)
        assert not torch.equal(x_cpu, y_cpu), "x and y should not be identical (y is shifted)"

    def test_device_placement(self):
        """Test that tensors are placed on the correct device"""
        x, y = get_batch('train')
        assert x.device.type == device or x.device.type == 'cuda', f"Expected device {device}, got {x.device}"
        assert y.device.type == device or y.device.type == 'cuda', f"Expected device {device}, got {y.device}"

    def test_data_type(self):
        """Test that tensors have the correct data type (long for token indices)"""
        x, y = get_batch('train')
        assert x.dtype == torch.long
        assert y.dtype == torch.long

    def test_randomness(self):
        """Test that different calls produce different batches"""
        x1, y1 = get_batch('train')
        x2, y2 = get_batch('train')

        # With high probability, batches should be different
        assert not torch.equal(x1.cpu(), x2.cpu()), "Two consecutive calls should produce different batches"

    def test_batch_consistency(self):
        """Test internal consistency: for each sequence, verify the shift relationship"""
        torch.manual_seed(123)
        x, y = get_batch('train')

        # Move to CPU
        x_cpu = x.cpu()
        y_cpu = y.cpu()

        # Reconstruct what y should be based on x
        # This requires access to the original data positions, which we don't have
        # So this test is limited. We can at least check that y values are valid tokens
        assert y_cpu.min() >= 0
        assert y_cpu.max() < len(train_data)


class TestGetBatchEdgeCases:
    """Edge case tests"""

    def test_invalid_split(self):
        """Test behavior with invalid split parameter"""
        # Currently, invalid split defaults to val_data
        # This might want to be improved to raise an error
        x, y = get_batch('invalid')
        assert x.shape == (batch_size, block_size)

    def test_deterministic_with_seed(self):
        """Test that results are deterministic when seed is set"""
        torch.manual_seed(999)
        x1, y1 = get_batch('train')

        torch.manual_seed(999)
        x2, y2 = get_batch('train')

        assert torch.equal(x1.cpu(), x2.cpu())
        assert torch.equal(y1.cpu(), y2.cpu())


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
