import net_3 as net
import data_reader
import data_processor

import torch
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------
log_mass_list = [0]
Z_list = [8.636]
bandwidth_21cm_list = [3]
bandwidth_target_list = [5]
epochs = 1
# -----------------------



for Z in Z_list:
    for log_mass_cutoff in log_mass_list:
        halo_stacked_o, cube_21cm_stacked_o, halo_stacked_blind_o, cube_21cm_stacked_blind_o = data_reader.get_stacked_input_cubes(Z, log_mass_cutoff)
        for bandwidth_21cm in bandwidth_21cm_list:
            for bandwidth_target in bandwidth_target_list:
                print(Z)
                print(log_mass_cutoff)
                print(bandwidth_21cm)
                print(bandwidth_target)


                cube_21cm_stacked = data_processor.average_cube_slices(cube_21cm_stacked_o, bandwidth_21cm)
                cube_21cm_stacked_blind = data_processor.average_cube_slices(cube_21cm_stacked_blind_o, bandwidth_21cm)


                halo_stacked = data_processor.dilate_halo_cube(halo_stacked_o, bandwidth_target)
                halo_stacked_blind = data_processor.dilate_halo_cube(halo_stacked_blind_o, bandwidth_target)


                cube_21cm_stacked = torch.from_numpy(cube_21cm_stacked).float()
                halo_stacked = torch.from_numpy(halo_stacked).float()
                halo_stacked_blind = torch.from_numpy(halo_stacked_blind).float()
                cube_21cm_stacked_blind = torch.from_numpy(cube_21cm_stacked_blind).float()


                train_ds = net.HaloSliceDataset(cube_21cm_stacked, halo_stacked)
                train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=0)

                validation_ds = net.HaloSliceDataset(cube_21cm_stacked_blind, halo_stacked_blind)
                validation_loader = DataLoader(validation_ds, batch_size=8, shuffle=True, num_workers=0)


                model = net.UNet2D(in_channels=1, out_channels=1, base=32)
                net.train(model, train_loader, validation_loader, device, epochs, lr=1e-4)

                print('trained')

                torch.save(model.state_dict(), "model_co_count_" + str(Z) + "_" + str(log_mass_cutoff) + "_" + str(bandwidth_target) + "_" + str(bandwidth_21cm) + ".pth")





