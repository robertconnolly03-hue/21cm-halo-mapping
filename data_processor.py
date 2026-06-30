import numpy as np
import torch
from scipy.ndimage import uniform_filter1d, maximum_filter


def pearson_corr(pred, target, eps=1e-8):
    pred = pred.reshape(pred.size(0), -1)
    target = target.reshape(target.size(0), -1)

    pred = pred - pred.mean(dim=1, keepdim=True)
    target = target - target.mean(dim=1, keepdim=True)

    pred = pred / (pred.std(dim=1, keepdim=True) + eps)
    target = target / (target.std(dim=1, keepdim=True) + eps)

    corr = (pred * target).mean(dim=1)
    return corr.mean()

def pixels_frequency_conversion(pixels, Z):
    MPC = (244/250) * pixels

    H_Z = 70.1 * (0.27 * (1+Z)**3 + 0.73)**0.5

    frequency = (MPC * H_Z * 1420)/((1+Z)**2 * 3*10**5)

    return frequency
    
    
    

def clip_cube(cube, max_val):
    cube = np.clip(cube, -100, max_val)
    return cube

def average_cube_slices(cube, bandwidth_MPC):
    averaged_cube = uniform_filter1d(cube, size=int(bandwidth_MPC), axis=2, mode="wrap")
    return averaged_cube
    
def dilate_halo_cube_old(cube, bandwidth_MPC):
    structure = np.ones((1,1,bandwidth_MPC))
    reduced_bandwidth = int((bandwidth_MPC-1)/2)
    padded_cube = np.pad(cube, ((reduced_bandwidth,reduced_bandwidth),(0,0),(0,0)), mode="wrap")
    dilated_cube = binary_dilation(padded_cube, structure=structure)
    return dilated_cube[reduced_bandwidth:-reduced_bandwidth,:,:]

def dilate_halo_cube_old(cube, bandwidth_MPC):
    return maximum_filter(
        cube.astype(np.float32),
        size=(1, 1, bandwidth_MPC),
        mode="wrap"
    )


def dilate_halo_cube(cube, bandwidth_MPC):
    cube = np.asarray(cube, dtype=np.float32)
    dilated_cube = np.zeros(cube.shape)
    for i in range(cube.shape[2]):
        for j in range(bandwidth_MPC):
            slice_index = i - bandwidth_MPC + j + 1
            if slice_index < 0:
                slice_index = cube.shape[2] + slice_index
            elif slice_index > cube.shape[2]:
                slice_index = slice_index - cube.shape[2]
            dilated_cube[:, :, i] += cube[:, :, slice_index]
    return dilated_cube 
        

def rotate_and_stack_cube(cube):
    cube_xy = cube                         
    cube_xz = cube.transpose(0, 2, 1)       
    cube_yz = cube.transpose(1, 2, 0)       

    
    return cube_xy, cube_xz, cube_yz

def get_cube_rotations(cube):
    cube = torch.from_numpy(cube).float()
    
    cube_90 = torch.rot90(cube, k=1, dims=(0, 1))
    cube_180 = torch.rot90(cube, k=2, dims=(0, 1))
    cube_270 = torch.rot90(cube, k=3, dims=(0, 1))
    
    return [cube, cube_90, cube_180, cube_270]
    




