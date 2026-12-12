import numpy as np
import time
import os
from pathlib import Path


import data_processor


omega = 0.27
L_box = 244
N_part = 4000
h = 0.701

path_21cm_data = Path(os.environ.get("SIGNAL_DIR", "data/signal"))
path_halo_data = Path(os.environ.get("HALO_DIR", "data/haloes"))


def get_21cm_cube(Z):
    import tools21cm as t2c

    d_file = t2c.DensityFile(str(path_21cm_data / f"{Z}n_all.dat"))
    density = d_file.cgs_density

    xf = t2c.XfracFile(str(path_21cm_data / f"xfrac3d_{Z}.bin"))
    ionising_fraction = xf.xi

    temperature_21cm_cube = t2c.calc_dt(ionising_fraction, density, float(Z))
    temperature_21cm_cube_reduced = t2c.subtract_mean_signal(temperature_21cm_cube, 0)

    return temperature_21cm_cube_reduced


def get_halo_count_cube(Z, cuttoff_log_mass):

    import pandas as pd

    start = time.perf_counter()
    halo_data_df = pd.read_csv(
        path_halo_data / f"{Z}halo.dat",
        header=None,
        sep=r"\s+",
        usecols=[0, 1, 2, 17]
    ).iloc[::2]
    end = time.perf_counter()
    print(f"{end - start:.6f} seconds")


    halo_positions = halo_data_df[[0, 1, 2]].to_numpy(dtype=np.float32)
    halo_mass = halo_data_df[17].to_numpy(dtype=np.float32)

    N_halo = halo_mass/8
    unit_const = 2.775*10**11
    M_part = omega * (L_box**3 / (N_part**3*h))
    M_halo = N_halo * M_part * unit_const


    halo_positions = (halo_positions / 8000.0) * 250


    halo_log_mass = np.log10(M_halo)
    mask = halo_log_mass > cuttoff_log_mass
    cutoff_halo_positions = halo_positions[mask]


    halo_cube = np.zeros((250, 250, 250), dtype=np.float32)

    cutoff_halo_positions = np.subtract(cutoff_halo_positions, 1)
    x, y, z = cutoff_halo_positions.T

    x = x.astype(np.int64)
    y = y.astype(np.int64)
    z = z.astype(np.int64)

    np.add.at(halo_cube, (x, y, z), 1)


    return halo_cube


def get_stacked_input_cubes(Z, cutoff):
    print('getting input cubes')
    halo_count_cubes = []
    cubes_21cm = []
    halo_count_cubes_blind = []
    cubes_21cm_blind = []
    # Match the catalogue by its full redshift. Ignore other files in the folder.
    catalogues = []
    for path in path_halo_data.glob("*halo.dat"):
        prefix = path.name[:-len("halo.dat")]
        try:
            if float(prefix) == float(Z):
                catalogues.append(prefix)
        except ValueError:
            continue
    if not catalogues:
        raise FileNotFoundError(f"No halo catalogue for z={Z} in {path_halo_data}")
    if len(catalogues) > 1:
        raise ValueError(f"Multiple halo catalogues for z={Z} in {path_halo_data}")
    redshift = catalogues[0]
    halo_count_cube = get_halo_count_cube(redshift, cutoff)
    cube_21cm = get_21cm_cube(redshift)

    halo_count_cube_xy, halo_count_cube_xz, halo_count_cube_yz = data_processor.rotate_and_stack_cube(halo_count_cube)
    cube_21cm_xy, cube_21cm_xz, cube_21cm_yz = data_processor.rotate_and_stack_cube(cube_21cm)

    halo_count_cube_xy_rotations = data_processor.get_cube_rotations(halo_count_cube_xy)
    halo_count_cube_xz_rotations = data_processor.get_cube_rotations(halo_count_cube_xz)

    cube_21cm_xy_rotations = data_processor.get_cube_rotations(cube_21cm_xy)
    cube_21cm_xz_rotations = data_processor.get_cube_rotations(cube_21cm_xz)

    for i in range(len(cube_21cm_xy_rotations)):

        halo_count_cubes.append(halo_count_cube_xy_rotations[i])
        halo_count_cubes.append(halo_count_cube_xz_rotations[i])

        cubes_21cm.append(cube_21cm_xy_rotations[i])
        cubes_21cm.append(cube_21cm_xz_rotations[i])

    halo_count_cubes_blind.append(halo_count_cube_yz)
    cubes_21cm_blind.append(cube_21cm_yz)


    halo_stacked = np.concatenate(halo_count_cubes, axis=2)
    cube_21cm_stacked = np.concatenate(cubes_21cm, axis=2)

    halo_stacked_blind = np.concatenate(halo_count_cubes_blind, axis=2)
    cube_21cm_stacked_blind = np.concatenate(cubes_21cm_blind, axis=2)

    print('input cubes returned')
    return halo_stacked, cube_21cm_stacked, halo_stacked_blind, cube_21cm_stacked_blind
