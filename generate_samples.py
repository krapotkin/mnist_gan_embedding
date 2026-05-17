#!/usr/bin/env python
"""Generate sample digits 1, 2, 3 from all models and save as images."""

import os
import sys
import torch
import numpy as np
from PIL import Image

# Add project to path
sys.path.insert(0, '/opt/data/workspace/projects/mnist_gan_embedding')

from mnist_gan_embedding.models import ConditionalGenerator
from mnist_gan_embedding.train_wgan_gp import Generator as WGAN_Generator
from mnist_gan_embedding.train_ebm import EBM, sample_from_mcmc

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR = "/opt/data/workspace/tmp/mnist_gan_embedding/samples_comparison"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def save_image(img, path):
    """Save a single image from tensor to PNG."""
    img = ((img + 1) / 2).clamp(0, 1).cpu()
    img = img.squeeze().numpy() * 255
    img = img.astype(np.uint8)
    Image.fromarray(img, mode='L').save(path)

def generate_from_cgann(generator, digits, prefix, output_dir):
    """Generate images from Conditional GAN."""
    generator.eval()
    for digit in digits:
        for i in range(4):
            z = torch.randn(1, 200).to(DEVICE)
            label = torch.tensor([digit]).to(DEVICE)
            with torch.no_grad():
                img = generator(z, label)
            path = os.path.join(output_dir, f"{prefix}_class_{digit}_sample_{i}.png")
            save_image(img, path)
            print(f"  Saved: {path}")

def generate_from_wgan(generator, digits, prefix, output_dir):
    """Generate images from WGAN-GP."""
    generator.eval()
    for digit in digits:
        for i in range(4):
            z = torch.randn(1, 100).to(DEVICE)
            label = torch.tensor([digit]).to(DEVICE)
            with torch.no_grad():
                img = generator(z, label)
            path = os.path.join(output_dir, f"{prefix}_class_{digit}_sample_{i}.png")
            save_image(img, path)
            print(f"  Saved: {path}")

def generate_from_ebm(ebm, digits, prefix, output_dir):
    """Generate images from EBM using MCMC sampling."""
    ebm.eval()
    for digit in digits:
        for i in range(4):
            samples = torch.randn(1, 1, 28, 28).to(DEVICE)
            labels = torch.tensor([digit]).to(DEVICE)
            samples = sample_from_mcmc(
                ebm, samples, labels,
                num_steps=50, step_size=0.02, noise_std=0.02
            )
            path = os.path.join(output_dir, f"{prefix}_class_{digit}_sample_{i}.png")
            save_image(samples, path)
            print(f"  Saved: {path}")

def main():
    print(f"Using device: {DEVICE}\n")

    # --- CGAN (Baseline) ---
    print("1. Generating from CGAN (Epoch 30)...")
    cgann = ConditionalGenerator().to(DEVICE)
    cgann.load_state_dict(torch.load("/opt/data/workspace/tmp/mnist_gan_embedding/logs/gan_cgan/generator_epoch_030.pth", map_location=DEVICE, weights_only=True))
    generate_from_cgann(cgann, [1, 2, 3], "cgan", OUTPUT_DIR)
    print()

    # --- WGAN-GP ---
    print("2. Generating from WGAN-GP (Epoch 50)...")
    wgan = WGAN_Generator(latent_dim=100).to(DEVICE)
    wgan.load_state_dict(torch.load("/opt/data/workspace/tmp/mnist_gan_embedding/models/wgan_gp/generator_epoch_050.pth", map_location=DEVICE, weights_only=True))
    generate_from_wgan(wgan, [1, 2, 3], "wgan_gp", OUTPUT_DIR)
    print()

    # --- EBM ---
    print("3. Generating from EBM (Epoch 20)...")
    ebm = EBM().to(DEVICE)
    ebm.load_state_dict(torch.load("/opt/data/workspace/tmp/mnist_gan_embedding/models/ebm/ebm_epoch_020.pth", map_location=DEVICE, weights_only=True))
    generate_from_ebm(ebm, [1, 2, 3], "ebm", OUTPUT_DIR)
    print()

    print(f"Done! All images saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
