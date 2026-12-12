import torch
import data_reader
import cube_displayer
import data_processor
import torch.nn.functional as F
import os

import net_3 as net

# ------------------
Z = 8.636
bandwidth_21cm = 3
bandwidth_target = 5
log_mass_cutoff = 0  # Match the example in train.py
# ------------------




halo_stacked, cube_21cm_stacked, halo_stacked_blind, cube_21cm_stacked_blind = data_reader.get_stacked_input_cubes(Z, log_mass_cutoff)

cube_21cm_stacked = data_processor.average_cube_slices(cube_21cm_stacked, bandwidth_21cm)
cube_21cm_stacked_blind = data_processor.average_cube_slices(cube_21cm_stacked_blind, bandwidth_21cm)


halo_stacked = data_processor.dilate_halo_cube(halo_stacked, bandwidth_target)
halo_stacked_blind = data_processor.dilate_halo_cube(halo_stacked_blind, bandwidth_target)


cube_21cm_stacked = torch.from_numpy(cube_21cm_stacked).float()
halo_stacked = torch.from_numpy(halo_stacked).float()
halo_stacked_blind = torch.from_numpy(halo_stacked_blind).float()
cube_21cm_stacked_blind = torch.from_numpy(cube_21cm_stacked_blind).float()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model_and_predict(cube_21cm_stacked_blind, model_path):
    model = net.UNet2D(in_channels=1, out_channels=1, base=32)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    with torch.no_grad():
        pred_cube = torch.stack(
            [
                net.predict_slice(model, cube_21cm_stacked_blind, k, device)
                for k in range(cube_21cm_stacked_blind.shape[2])
            ],
            dim=2
        )

    return pred_cube



pred_cube = load_model_and_predict(cube_21cm_stacked_blind, "model_co_count_" + str(Z) + "_" + str(log_mass_cutoff) + "_" + str(bandwidth_target) + "_" + str(bandwidth_21cm) + ".pth")


x = pred_cube
y = halo_stacked_blind
corr1 = data_processor.pearson_corr(x, y)

print(corr1)


cube_displayer.Display(
    [cube_21cm_stacked_blind, pred_cube, halo_stacked_blind],
)








