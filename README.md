# 21cm Halo Reconstruction with U-Net

This project uses a U-Net convolutional neural network implemented in PyTorch to reconstruct dark matter halo distributions from simulated 21 cm brightness temperature maps generated during the Epoch of Reionization.

The code is designed to work with simulation outputs from **CUBEP3M**, **C2-Ray**, and **tools21cm**.

## Requirements

- Windows
- Python 3.x

Required packages:

- tkinter
- numpy
- pandas
- matplotlib
- scipy
- torch
- tools21cm

## Project Files

### `train.py`

Trains the U-Net model using the parameters specified at the top of the script.

For every parameter combination, the network is trained and the resulting model is automatically saved.

### `net_loader.py`

Loads a trained model and displays predictions for the selected model configuration.

### `data_reader.py`

Loads and processes the simulation data.

Before running, update the file paths to:

- Halo catalogue (`Zhalo.data`)
- Ionisation fraction (`xfrac3dZ.bin`)
- Density field (`Zn_all.dat`)

## Directory Structure

Keep all source files in the same directory.

```
project/
│
├── train.py
├── net.py
├── net_loader.py
├── data_reader.py
├── plotting.py
└── README.md
```

Trained network models are saved in the same directory as `train.py` unless another output path is specified.

## Notes

This repository contains the training and analysis code only. Simulation data generated using CUBEP3M and C2-Ray is not included and must be obtained separately.
