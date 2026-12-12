# Mapping dark matter haloes from the 21 cm signal

**Can a map of hydrogen tell us where early galaxies formed?** For my final-year physics project at the University of Sussex, I trained a U-Net to estimate the distribution of dark matter haloes from a simulated radio signal. Haloes trace the regions where galaxies can form.

![Simulated hydrogen signal, network prediction and target halo count at redshift 6.757, with a billion solar mass threshold](docs/maps-low.jpg)

Read the panels from left to right. The network sees the hydrogen map, produces the middle prediction and is evaluated against the halo catalogue on the right. It picks up the large-scale pattern but smooths away much of the fine detail. The panels use different colour scales.

## A question about mass

A group of small haloes can leave a signal that is hard to distinguish from the effect of a single massive one. I changed the minimum mass included in the target maps to see how well the network could locate just the heaviest haloes.

At the same redshift, raising the threshold from a billion to a hundred billion solar masses leaves a much sparser target.

![At the higher mass threshold, the halo count map is sparse and the prediction is less informative](docs/maps-high.jpg)

**The correlation fell at every one of the six snapshots.** The graph shows spatial correlation between predicted and simulated maps. The horizontal axis is logarithmic. Each step to the right raises the mass threshold by a factor of ten.

![Correlation declines across all six redshifts as the minimum halo mass increases](docs/correlation.jpg)

## How I checked the result

My first results looked unusually good. The six snapshots followed the same simulated universe over time, so the same structures could appear in both training and test data. I trained on XY and XZ slices, including rotations, and reserved the YZ orientation for validation.

That measures performance from another direction within one simulation. A separate simulation would be needed to assess generalisation to a new volume. The maps here are simulated and the parameter sweep used relatively short training runs.

My supervisor, Prof. Ilian Iliev, proposed the research question. I wrote the Python pipeline, trained the models and analysed the results. The project received a **90% supervision mark**. In his feedback, Prof. Iliev wrote that the results “might be included in future publication”.

## Try the model without the simulation data

From the repository root in a Python virtual environment, run

```bash
python -m pip install numpy scipy torch
python check_model.py
```

This [small CPU check](check_model.py) builds a synthetic cube, verifies which slices are held out, runs a reduced U-Net and checks the loss and gradients before an optimiser step. It tests the code path only. The figures above come from the original research runs.

## Run the original pipeline

The CUBEP³M halo and density outputs, C²-Ray ionisation files and trained weights are external to this repository. Use compatible data with the same grid conventions as [the reader](data_reader.py). Check the mass conversion, catalogue layout and grid size before substituting another simulation.

1. Install the additional packages with `python -m pip install tools21cm pandas matplotlib`. The desktop viewer needs Tk.
2. For the default redshift, supply `data/signal/8.636n_all.dat`, `data/signal/xfrac3d_8.636.bin` and `data/haloes/8.636halo.dat`. The environment variables `SIGNAL_DIR` and `HALO_DIR` override those two folders.
3. Choose redshifts, mass cutoffs, bandwidths and epochs in [train.py](train.py). Run `python train.py`. Each parameter combination writes a local weights file. Repeating a combination overwrites the previous file.
4. Match the parameters in [the viewer](net%20loader.py) to your checkpoint and run `python "net loader.py"`. Use the arrow keys to move between slices.

[Data preparation](data_processor.py) · [U-Net and correlation loss](net_3.py) · [Slice viewer](cube_displayer.py)

*Figures from my BSc report, Reconstructing High-Redshift Halo Structure from Simulated 21cm Observations Using Convolutional Neural Networks, figures 5, 7 and 18.*
