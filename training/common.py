"""Shared ResNet U-Net blocks, augmentation and checkpoint writing from the original training code."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights

TARGET_SIZE = (256, 256)


def uniform(low, high):
    return low + (high - low) * torch.rand(()).item()


def augment_pair(image, mask):
    """Online augmentation. Image and mask share all geometric parameters."""
    if torch.rand(()).item() < 0.5:
        image = np.fliplr(image).copy()
        mask = np.fliplr(mask).copy()

    if torch.rand(()).item() < 0.5:
        angle = uniform(-10, 10)
        translation = (round(uniform(-8, 8)), round(uniform(-8, 8)))
        # Float images retain their continuous values; masks use nearest neighbor.
        im = Image.fromarray(image)
        ma = Image.fromarray(mask)
        transformed_image = np.asarray(im.rotate(
            angle, resample=Image.Resampling.BILINEAR,
            translate=translation, fillcolor=0), dtype=np.float32).copy()
        transformed_mask = (np.asarray(ma.rotate(
            angle, resample=Image.Resampling.NEAREST,
            translate=translation, fillcolor=0)) >= 0.5).astype(np.float32)
        # Avoid losing a substantial part of the annotated lesion at the border.
        if transformed_mask.sum() > 0 and transformed_mask.sum() >= 0.95 * mask.sum():
            image, mask = transformed_image, transformed_mask

    if torch.rand(()).item() < 0.5:
        brightness = uniform(0.9, 1.1)
        contrast = uniform(0.9, 1.1)
        valid = image > 0  # Keep black padding black.
        if valid.any():
            mean = image[valid].mean()
            image = np.where(valid, brightness * (mean + contrast * (image - mean)), 0)
            image = np.clip(image, 0, 1).astype(np.float32)

    return np.ascontiguousarray(image, dtype=np.float32), np.ascontiguousarray(mask, dtype=np.float32)


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class DecoderBlock(nn.Module):
    def __init__(self, cin, skip_channels, cout):
        super().__init__()
        self.conv = conv_block(cin + skip_channels, cout)

    def forward(self, x, skip):
        x = nn.functional.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class ResNetUNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        # Only the encoder starts from ImageNet weights. The decoder is new.
        self.encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.encoder.fc = nn.Identity()
        self.register_buffer('mean', torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('std', torch.tensor([.229,.224,.225]).view(1,3,1,1))
        self.dropout = nn.Dropout2d(.2)
        self.full_res = conv_block(1, 16)
        self.dec4 = DecoderBlock(512, 256, 128)
        self.dec3 = DecoderBlock(128, 128, 64)
        self.dec2 = DecoderBlock(64, 64, 32)
        self.dec1 = DecoderBlock(32, 64, 16)
        self.dec0 = DecoderBlock(16, 16, 16)
        self.output = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        e0 = self.full_res(x)
        rgb = (x.repeat(1,3,1,1)-self.mean)/self.std
        e = self.encoder
        e1 = e.relu(e.bn1(e.conv1(rgb)))
        e2 = e.layer1(e.maxpool(e1))
        e3 = e.layer2(e2)
        e4 = e.layer3(e3)
        x = self.dropout(e.layer4(e4))
        x = self.dec4(x,e4)
        x = self.dec3(x,e3)
        x = self.dec2(x,e2)
        x = self.dec1(x,e1)
        x = self.dec0(x,e0)
        return self.output(x)


def atomic_save(obj, path):
    temp = path.with_suffix('.tmp')
    torch.save(obj, temp)
    temp.replace(path)
