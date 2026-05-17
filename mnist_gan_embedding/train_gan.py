"""Training script for Conditional GAN on MNIST."""

import argparse
import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms

from .clearml_logger import ClearMLLogger
from .models import ConditionalDiscriminator, ConditionalGenerator


def smooth_labels(labels: torch.Tensor, smoothing: float = 0.1) -> torch.Tensor:
    """Apply label smoothing."""
    with torch.no_grad():
        labels = labels * (1 - smoothing) + 0.5 * smoothing
    return labels


def train_gan(
    latent_dim: int = 200,
    batch_size: int = 128,
    lr: float = 0.0001,
    epochs: int = 30,
    num_classes: int = 10,
    output_dir: str = ".",
    data_dir: str = "./data",
    clearml_project: str = "mnist-gan-embedding",
    clearml_task: Optional[str] = None,
    disable_clearml: bool = False,
) -> None:
    """Train Conditional GAN on MNIST."""
    # Paths
    generated_dir = os.path.join(output_dir, "generated")
    logs_dir = os.path.join(output_dir, "logs", "gan_cgan")
    os.makedirs(generated_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    # Data
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    dataset = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Models
    G = ConditionalGenerator(latent_dim=latent_dim, num_classes=num_classes).to(device)
    D = ConditionalDiscriminator(img_size=28 * 28, num_classes=num_classes).to(device)

    # Loss and optimizers
    criterion = nn.BCELoss()
    optimizer_G = optim.AdamW(G.parameters(), lr=lr, betas=(0.5, 0.999))
    optimizer_D = optim.AdamW(D.parameters(), lr=lr, betas=(0.5, 0.999))

    # TensorBoard
    writer = SummaryWriter(logs_dir)

    # ClearML logger
    clearml_logger = ClearMLLogger(
        project_name=clearml_project,
        task_name=clearml_task,
        enabled=not disable_clearml,
    )
    clearml_logger.log_hyperparams({
        "latent_dim": latent_dim,
        "batch_size": batch_size,
        "lr": lr,
        "epochs": epochs,
        "num_classes": num_classes,
    })

    print("Starting training...")
    for epoch in range(epochs):
        d_losses, g_losses = [], []

        for i, (imgs, labels) in enumerate(dataloader):
            real = imgs.to(device)
            real_labels = labels.to(device)
            batch_len = real.size(0)

            # Train Discriminator
            z = torch.randn(batch_len, latent_dim).to(device)
            fake_labels = torch.randint(0, num_classes, (batch_len,)).to(device)
            fake = G(z, fake_labels).detach()

            real_labels_smooth = smooth_labels(torch.ones(batch_len, 1).to(device), 0.1)
            fake_labels_smooth = smooth_labels(torch.zeros(batch_len, 1).to(device), 0.1)

            d_loss_real = criterion(D(real, real_labels), real_labels_smooth)
            d_loss_fake = criterion(D(fake, fake_labels), fake_labels_smooth)
            d_loss = d_loss_real + d_loss_fake

            optimizer_D.zero_grad()
            d_loss.backward()
            optimizer_D.step()

            # Train Generator
            z = torch.randn(batch_len, latent_dim).to(device)
            fake_labels = torch.randint(0, num_classes, (batch_len,)).to(device)
            gen_imgs = G(z, fake_labels)
            output = D(gen_imgs, fake_labels)

            real_labels_smooth = smooth_labels(torch.ones(batch_len, 1).to(device), 0.1)
            g_loss = criterion(output, real_labels_smooth)

            optimizer_G.zero_grad()
            g_loss.backward()
            optimizer_G.step()

            d_losses.append(d_loss.item())
            g_losses.append(g_loss.item())

        # Logging
        avg_d_loss = np.mean(d_losses)
        avg_g_loss = np.mean(g_losses)
        writer.add_scalar("Loss/Discriminator", avg_d_loss, epoch)
        writer.add_scalar("Loss/Generator", avg_g_loss, epoch)
        clearml_logger.log_scalars(
            {"Discriminator_Loss": avg_d_loss, "Generator_Loss": avg_g_loss},
            step=epoch,
        )

        print(
            f"[Epoch {epoch+1:03d}/{epochs:03d}] [D loss: {avg_d_loss:.4f}] [G loss: {avg_g_loss:.4f}]"
        )

        # Generate validation images
        G.eval()
        with torch.no_grad():
            for digit in range(num_classes):
                z = torch.randn(1, latent_dim).to(device)
                label = torch.tensor([digit]).to(device)
                gen_img = G(z, label)
                gen_img = (gen_img.view(28, 28).cpu().numpy() + 1) / 2 * 255
                gen_img = gen_img.astype("uint8")
                img = Image.fromarray(gen_img, mode="L")
                img.save(os.path.join(generated_dir, f"epoch_{epoch+1:03d}_digit_{digit:02d}.png"))
                # Log image to ClearML
                clearml_logger.log_image(
                    name=f"digit_{digit:02d}",
                    image=img,
                    step=epoch,
                )
        G.train()

        # Save models after each epoch
        torch.save(G.state_dict(), os.path.join(logs_dir, f"generator_epoch_{epoch+1:03d}.pth"))
        torch.save(D.state_dict(), os.path.join(logs_dir, f"discriminator_epoch_{epoch+1:03d}.pth"))
        print(f"Models saved after epoch {epoch+1}")

    print("Training completed!")
    writer.close()
    clearml_logger.finish()


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Train Conditional GAN on MNIST")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./workspace/tmp/mnist_gan_embedding",
        help="Path to output directory (default: ./workspace/tmp/mnist_gan_embedding)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./workspace/datasets/MNIST",
        help="Path to data directory (default: ./workspace/datasets/MNIST)",
    )
    parser.add_argument(
        "--latent-dim", type=int, default=200, help="Latent vector dimension (default: 200)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=128, help="Batch size (default: 128)"
    )
    parser.add_argument(
        "--lr", type=float, default=0.0001, help="Learning rate (default: 0.0001)"
    )
    parser.add_argument(
        "--epochs", type=int, default=30, help="Number of epochs (default: 30)"
    )
    parser.add_argument(
        "--num-classes", type=int, default=10, help="Number of classes (default: 10)"
    )

    # ClearML arguments
    parser.add_argument(
        "--clearml-project",
        type=str,
        default="mnist-gan-embedding",
        help="ClearML project name (default: mnist-gan-embedding)",
    )
    parser.add_argument(
        "--clearml-task",
        type=str,
        default=None,
        help="ClearML task name (default: None, uses timestamp)",
    )
    parser.add_argument(
        "--disable-clearml",
        action="store_true",
        help="Disable ClearML logging",
    )

    args = parser.parse_args()

    train_gan(
        latent_dim=args.latent_dim,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        num_classes=args.num_classes,
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        clearml_project=args.clearml_project,
        clearml_task=args.clearml_task,
        disable_clearml=args.disable_clearml,
    )


if __name__ == "__main__":
    main()
