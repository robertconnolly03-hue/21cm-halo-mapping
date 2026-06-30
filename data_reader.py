import tools21cm as t2c
import numpy as np
import pandas as pd
import time
import os


import data_processor


omega = 0.27
L_box = 244
N_part = 4000
h = 0.701

path_21cm_data = 
path_halo_data =

def get_21cm_cube(Z):
   
    d_file = t2c.DensityFile(path_21cm_data + str(Z) + "n_all.dat")
    density = d_file.cgs_density

    xf = t2c.XfracFile(path_21cm_data + "xfrac3d_" + str(Z) + ".bin")
    ionising_fraction = xf.xi

    temprature_21cm_cube = t2c.calc_dt(ionising_fraction, density, float(Z))
    temprature_21cm_cube_reduced = t2c.subtract_mean_signal(temprature_21cm_cube, 0)

    return temprature_21cm_cube_reduced


def get_halo_count_cube(Z, cuttoff_log_mass):

    start = time.perf_counter()
    halo_data_df = pd.read_csv(
    path_halo_data + str(Z) + "halo.dat",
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
    for file_name in os.listdir(path_halo_data):
        if float(file_name[:5]) == Z:
            halo_count_cube = get_halo_count_cube(file_name[:5], cutoff)
            cube_21cm = get_21cm_cube(file_name[:5])

            halo_count_cube_xy, halo_count_cube_xz, halo_count_cube_yz = data_processor.rotate_and_stack_cube(halo_count_cube)
            cube_21cm_xy, cube_21cm_xz, cube_21cm_yz = data_processor.rotate_and_stack_cube(cube_21cm)

            halo_count_cube_xy_roations = data_processor.get_cube_rotations(halo_count_cube_xy)
            halo_count_cube_xz_roations = data_processor.get_cube_rotations(halo_count_cube_xz)

            cube_21cm_xy_roations = data_processor.get_cube_rotations(cube_21cm_xy)
            cube_21cm_xz_roations = data_processor.get_cube_rotations(cube_21cm_xz)
   
            for i in range(len(cube_21cm_xy_roations)):

                halo_count_cubes.append(halo_count_cube_xy_roations[i])
                halo_count_cubes.append(halo_count_cube_xz_roations[i])
                
                cubes_21cm.append(cube_21cm_xy_roations[i])
                cubes_21cm.append(cube_21cm_xz_roations[i])

            halo_count_cubes_blind.append(halo_count_cube_yz)
            cubes_21cm_blind.append(cube_21cm_yz)

    
 
    halo_stacked = np.concatenate(halo_count_cubes, axis=2)
    cube_21cm_stacked = np.concatenate(cubes_21cm, axis=2)

    halo_stacked_blind = np.concatenate(halo_count_cubes_blind, axis=2)
    cube_21cm_stacked_blind = np.concatenate(cubes_21cm_blind, axis=2)
    
    print('input cubes returned')
    return halo_stacked, cube_21cm_stacked, halo_stacked_blind, cube_21cm_stacked_blind



