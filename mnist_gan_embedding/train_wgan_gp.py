"""Training script for WGAN-GP (Wasserstein GAN with Gradient Penalty) for MNIST.

WGAN-GP improves upon standard GAN by:
1. Using Wasserstein distance (Earth Mover's distance) as loss
2. Adding gradient penalty to enforce Lipschitz constraint
3. Removing discriminator clipping (more stable training)

Key differences from standard GAN:
- Discriminator is called "Critic" (no sigmoid, outputs scalar)
- Loss is Wasserstein distance: E[critic(real)] - E[critic(fake)]
- Gradient penalty: lambda * (||grad(critic)|| - 1)^2
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms


class Critic(nn.Module):
    """WGAN Critic - outputs scalar values (higher = more real)."""

    def __init__(self, img_size: int = 28 * 28, num_classes: int = 10, hidden_dim: int = 256):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, num_classes)
        self.model = nn.Sequential(
            nn.Linear(img_size + num_classes, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, img: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Forward pass - returns scalar value (higher = more real)."""
        label_input = self.label_emb(labels)
        x = torch.cat([img.view(img.size(0), -1), label_input], dim=1)
        return self.model(x)


class Generator(nn.Module):
    """Generator network for WGAN-GP."""

    def __init__(self, latent_dim: int = 100, num_classes: int = 10, hidden_dim: int = 256):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, num_classes)
        self.model = nn.Sequential(
            nn.Linear(latent_dim + num_classes, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, 28 * 28),
            nn.Tanh(),  # Output in [-1, 1]
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Generate images from latent vector and labels."""
        label_input = self.label_emb(labels)
        x = torch.cat([z, label_input], dim=1)
        return self.model(x).view(x.size(0), 1, 28, 28)


def compute_gradient_penalty(
    critic: Critic,
    real_imgs: torch.Tensor,
    fake_imgs: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    lambda_gp: float = 10.0,
) -> torch.Tensor:
    """
    Compute gradient penalty for WGAN-GP.

    Enforces Lipschitz constraint by penalizing gradients with norm != 1.

    Args:
        critic: Critic network
        real_imgs: Real images
        fake_imgs: Fake images
        labels: Class labels
        device: Device to compute on
        lambda_gp: Gradient penalty weight

    Returns:
        Gradient penalty loss
    """
    # Random interpolation weight
    alpha = torch.rand(real_imgs.size(0), 1, 1, 1).to(device)

    # Interpolated images
    interpolates = (alpha * real_imgs + (1 - alpha) * fake_imgs).requires_grad_(True)

    # Compute critic score
    d_interpolate = critic(interpolates, labels)

    # Compute gradients
    gradients = torch.autograd.grad(
        outputs=d_interpolate,
        inputs=interpolates,
        grad_outputs=torch.ones_like(d_interpolate),
        create_graph=True,
        retain_graph=True,
    )[0]

    # Flatten gradients
    gradients = gradients.view(gradients.size(0), -1)

    # Compute gradient norm
    gradient_norm = gradients.norm(2, dim=1)

    # Penalty: (||grad|| - 1)^2
    penalty = ((gradient_norm - 1) ** 2).mean()

    return lambda_gp * penalty


def train_wgan_gp(
    output_dir: str = "./workspace/tmp/mnist_gan_embedding",
    data_dir: str = "./workspace/datasets/MNIST",
    latent_dim: int = 100,
    batch_size: int = 64,
    n_critic: int = 5,  # Train critic more often than generator
    lr: float = 0.0002,
    beta1: float = 0.5,
    beta2: float = 0.999,
    epochs: int = 100,
    lambda_gp: float = 10.0,
    save_interval: int = 10,
):
    """Train WGAN-GP for MNIST generation.

    Args:
        output_dir: Directory to save logs and models
        data_dir: Directory containing MNIST dataset
        latent_dim: Dimension of latent vector
        batch_size: Batch size
        n_critic: Number of critic updates per generator update
        lr: Learning rate
        beta1: Beta1 for Adam optimizer
        beta2: Beta2 for Adam optimizer
        epochs: Number of training epochs
        lambda_gp: Gradient penalty weight
        save_interval: Epoch interval for saving checkpoints
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create output directories
    logs_dir = os.path.join(output_dir, "logs", "wgan_gp")
    models_dir = os.path.join(output_dir, "models", "wgan_gp")
    generated_dir = os.path.join(output_dir, "generated_wgan_gp")
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(generated_dir, exist_ok=True)

    # Initialize networks
    generator = Generator(latent_dim=latent_dim).to(device)
    critic = Critic().to(device)

    # Optimizers
    optimizer_G = optim.Adam(generator.parameters(), lr=lr, betas=(beta1, beta2))
    optimizer_C = optim.Adam(critic.parameters(), lr=lr, betas=(beta1, beta2))

    # TensorBoard writer
    writer = SummaryWriter(logs_dir)

    # Load MNIST data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # Normalize to [-1, 1]
    ])
    train_dataset = datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    print(f"Training WGAN-GP for {epochs} epochs...")
    print(f"Latent dim: {latent_dim}, Batch size: {batch_size}")
    print(f"N-critic: {n_critic}, LR: {lr}, Lambda GP: {lambda_gp}")

    global_step = 0

    for epoch in range(epochs):
        generator.train()
        critic.train()

        for i, (real_imgs, labels) in enumerate(train_loader):
            real_imgs = real_imgs.to(device)
            labels = labels.to(device)
            batch_size_actual = real_imgs.size(0)

            # ====================
            # Train Critic
            # ====================
            optimizer_C.zero_grad()

            # Real images
            real_pred = critic(real_imgs, labels)
            real_loss = -real_pred.mean()  # Maximize critic(real)

            # Fake images
            z = torch.randn(batch_size_actual, latent_dim).to(device)
            fake_imgs = generator(z, labels)
            fake_pred = critic(fake_imgs.detach(), labels)
            fake_loss = fake_pred.mean()  # Minimize critic(fake)

            # Total critic loss
            c_loss = real_loss + fake_loss
            c_loss.backward()
            optimizer_C.step()

            # Gradient penalty
            gp_loss = compute_gradient_penalty(critic, real_imgs, fake_imgs.detach(), labels, device, lambda_gp)
            gp_loss.backward()
            optimizer_C.step()

            # ====================
            # Train Generator (every n_critic steps)
            # ====================
            if i % n_critic == 0:
                optimizer_G.zero_grad()

                z = torch.randn(batch_size_actual, latent_dim).to(device)
                fake_imgs = generator(z, labels)
                fake_pred = critic(fake_imgs, labels)

                # Generator loss: maximize critic(fake)
                g_loss = -fake_pred.mean()
                g_loss.backward()
                optimizer_G.step()

            # ====================
            # Logging
            # ====================
            global_step += 1

            # Log critic metrics
            writer.add_scalar("Critic/RealLoss", real_loss.item(), global_step)
            writer.add_scalar("Critic/FakeLoss", fake_loss.item(), global_step)
            writer.add_scalar("Critic/Loss", c_loss.item(), global_step)
            writer.add_scalar("Critic/GradientPenalty", gp_loss.item(), global_step)
            writer.add_scalar("Critic/RealScore", real_pred.mean().item(), global_step)
            writer.add_scalar("Critic/FakeScore", fake_pred.mean().item(), global_step)

            # Log generator metrics (only when updated)
            if i % n_critic == 0:
                writer.add_scalar("Generator/Loss", g_loss.item(), global_step)
                writer.add_scalar("Generator/FakeScore", fake_pred.mean().item(), global_step)

                print(
                    f"[Epoch {epoch}/{epochs}] [Batch {i}/{len(train_loader)}] "
                    f"[C loss: {c_loss.item():.4f}] [GP: {gp_loss.item():.4f}] "
                    f"[G loss: {g_loss.item():.4f}] "
                    f"[Real score: {real_pred.mean().item():.4f}] "
                    f"[Fake score: {fake_pred.mean().item():.4f}]"
                )

        # Save checkpoint
        if (epoch + 1) % save_interval == 0 or epoch == epochs - 1:
            # Save models
            gen_path = os.path.join(models_dir, f"generator_epoch_{epoch+1:03d}.pth")
            crit_path = os.path.join(models_dir, f"critic_epoch_{epoch+1:03d}.pth")
            torch.save(generator.state_dict(), gen_path)
            torch.save(critic.state_dict(), crit_path)
            print(f"Saved checkpoints: {gen_path}, {crit_path}")

            # Generate samples
            generator.eval()
            with torch.no_grad():
                # Generate samples for each class
                for class_idx in range(10):
                    z = torch.randn(4, latent_dim).to(device)
                    class_labels = torch.full((4,), class_idx, dtype=torch.long).to(device)

                    samples = generator(z, class_labels)

                    for sample_idx, sample in enumerate(samples):
                        sample_path = os.path.join(
                            generated_dir,
                            f"class_{class_idx}_sample_{sample_idx}_epoch_{epoch+1}.png"
                        )
                        os.makedirs(os.path.dirname(sample_path), exist_ok=True)

                        # Denormalize and save
                        sample_img = ((sample + 1) / 2).clamp(0, 1).cpu()
                        sample_img = sample_img.squeeze().numpy() * 255
                        sample_img = sample_img.astype(np.uint8)
                        Image.fromarray(sample_img, mode='L').save(sample_path)

            generator.train()

    writer.close()
    print("WGAN-GP training completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train WGAN-GP for MNIST")
    parser.add_argument("--output-dir", type=str, default="./workspace/tmp/mnist_gan_embedding",
                        help="Output directory for logs and models")
    parser.add_argument("--data-dir", type=str, default="./workspace/datasets/MNIST",
                        help="Directory containing MNIST dataset")
    parser.add_argument("--latent-dim", type=int, default=100, help="Latent vector dimension")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--n-critic", type=int, default=5, help="Critic updates per generator update")
    parser.add_argument("--lr", type=float, default=0.0002, help="Learning rate")
    parser.add_argument("--beta1", type=float, default=0.5, help="Beta1 for Adam")
    parser.add_argument("--beta2", type=float, default=0.999, help="Beta2 for Adam")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--lambda-gp", type=float, default=10.0, help="Gradient penalty weight")
    parser.add_argument("--save-interval", type=int, default=10, help="Checkpoint save interval")

    args = parser.parse_args()

    train_wgan_gp(
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        latent_dim=args.latent_dim,
        batch_size=args.batch_size,
        n_critic=args.n_critic,
        lr=args.lr,
        beta1=args.beta1,
        beta2=args.beta2,
        epochs=args.epochs,
        lambda_gp=args.lambda_gp,
        save_interval=args.save_interval,
    )