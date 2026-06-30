import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import tools21cm as t2c
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import random
import numpy as np
import torch





print('running')


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        if diff_y != 0 or diff_x != 0:
            x = F.pad(
                x,
                [diff_x // 2, diff_x - diff_x // 2,
                 diff_y // 2, diff_y - diff_y // 2],
            )
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet2D(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base=32):
        super().__init__()
        self.inc = DoubleConv(in_channels, base)
        self.down1 = Down(base, base * 2)
        self.down2 = Down(base * 2, base * 4)
        self.down3 = Down(base * 4, base * 8)
        self.bottleneck = Down(base * 8, base * 16)

        self.up1 = Up(base * 16 + base * 8, base * 8)
        self.up2 = Up(base * 8 + base * 4, base * 4)
        self.up3 = Up(base * 4 + base * 2, base * 2)
        self.up4 = Up(base * 2 + base, base)

        self.outc = nn.Conv2d(base, out_channels, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.bottleneck(x4)

        x = self.up1(x5, x4)
        x = self.up2(x,  x3)
        x = self.up3(x,  x2)
        x = self.up4(x,  x1)
        return self.outc(x)

class HaloSliceDataset(Dataset):
    def __init__(self, cube_zyx, halo_target_mass_weighted):
        self.halo_target_mass_weighted = halo_target_mass_weighted
        self.cube = cube_zyx.float()
        self.Nx, self.Ny, self.Nz = self.cube.shape
  

    def __len__(self):
        return self.Nz

    def __getitem__(self, k):
        x = self.cube[:,:,k].unsqueeze(0)
        y = self.halo_target_mass_weighted[:,:,k].unsqueeze(0)
        return x, y


def pearson_corr_loss(pred, target, eps=1e-8):
    pred = pred.reshape(pred.size(0), -1)
    target = target.reshape(target.size(0), -1)

    pred = pred - pred.mean(dim=1, keepdim=True)
    target = target - target.mean(dim=1, keepdim=True)

    pred = pred / (pred.std(dim=1, keepdim=True) + eps)
    target = target / (target.std(dim=1, keepdim=True) + eps)

    corr = (pred * target).mean(dim=1)
    return 1 - corr.mean()


def train(model, train_loader, validation_loader, device, epochs, lr=1e-3):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for ep in range(1, epochs + 1):
        model.train()
        train_total = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device).float()
            yb = yb.to(device).float()

            opt.zero_grad()
            pred = model(xb)

            loss = pearson_corr_loss(pred, yb)

            loss.backward()
            opt.step()

            train_total += loss.item() * xb.size(0)

        model.eval()
        val_total = 0.0

        with torch.no_grad():
            for xb, yb in validation_loader:
                xb = xb.to(device).float()
                yb = yb.to(device).float()

                pred = model(xb)
                loss = pearson_corr_loss(pred, yb)

                val_total += loss.item() * xb.size(0)

        train_loss = train_total / len(train_loader.dataset)
        val_loss = val_total / len(validation_loader.dataset)

        print(f"Epoch {ep:03d} | train loss: {train_loss:.4f} | val loss: {val_loss:.4f}")

def train_old(model, train_loader, validation_loader, device, pos_weight, epochs, lr=1e-3):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    cos = nn.CosineSimilarity(dim=1)

    for ep in range(1, epochs + 1):
        model.train()
        train_total = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            opt.zero_grad()
            pred = model(xb)

            pred_flat = pred.view(pred.size(0), -1)
            yb_flat   = yb.view(yb.size(0), -1)

            sim = cos(pred_flat, yb_flat)
            loss = 1 - sim.mean()

            loss.backward()
            opt.step()

            train_total += loss.item() * xb.size(0)

        model.eval()
        val_total = 0.0

        with torch.no_grad():
            for xb, yb in validation_loader:
                xb = xb.to(device)
                yb = yb.to(device)

                pred = model(xb)

                pred_flat = pred.view(pred.size(0), -1)
                yb_flat   = yb.view(yb.size(0), -1)

                sim = cos(pred_flat, yb_flat)
                loss = 1 - sim.mean()

                val_total += loss.item() * xb.size(0)

        print(
            f"epoch {ep:02d} | "
            f"train loss {train_total / len(train_loader.dataset):.6f} | "
            f"val loss {val_total / len(validation_loader.dataset):.6f}"
        )


@torch.no_grad()
def predict_slice(model, cube_zyx, k, device):
    model.eval()
    xb = cube_zyx[:,:,k].unsqueeze(0).unsqueeze(0).to(device)
    logits = model(xb)[0,0].cpu()
    return logits

