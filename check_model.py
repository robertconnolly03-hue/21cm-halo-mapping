"""Exercise the input split and a CPU training step without simulation files."""
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import data_reader
from net_3 import HaloSliceDataset, UNet2D, pearson_corr_loss


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    cube = np.random.default_rng(42).normal(size=(32, 32, 32)).astype(np.float32)
    target = (cube > 1).astype(np.float32)
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        (folder / "8.636halo.dat").touch()
        (folder / "notes.txt").touch()
        with patch.object(data_reader, "path_halo_data", folder), \
             patch.object(data_reader, "get_halo_count_cube", return_value=target), \
             patch.object(data_reader, "get_21cm_cube", return_value=cube):
            y, x, held_y, held_x = data_reader.get_stacked_input_cubes(8.636, 0)
    assert x.shape == y.shape == (32, 32, 256)
    np.testing.assert_array_equal(held_x, cube.transpose(1, 2, 0))
    np.testing.assert_array_equal(held_y, target.transpose(1, 2, 0))
    pairs = HaloSliceDataset(torch.from_numpy(x), torch.from_numpy(y))
    inputs, targets = (torch.stack(batch) for batch in zip(pairs[0], pairs[1]))
    model = UNet2D(base=4)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-4)
    prediction = model(inputs)
    assert prediction.shape == targets.shape == (2, 1, 32, 32)
    loss = pearson_corr_loss(prediction, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimiser.step()
    print("Passed: 256 training slices, 32 held-out slices, one CPU update.")


if __name__ == "__main__":
    main()
