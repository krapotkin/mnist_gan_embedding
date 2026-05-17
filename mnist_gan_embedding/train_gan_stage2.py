"""Training script for Stage 2 GAN with embedding-based improvements and DPO."""

import argparse
import os
import sys
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms

from .clearml_logger import ClearMLLogger
from .models import ConditionalDiscriminator, ConditionalGenerator, EmbeddingNet


def load_embedding_net(embedding_path: str, device: torch.device) -> EmbeddingNet:
    """Load pre-trained embedding network."""
    model = EmbeddingNet(embedding_dim=128)
    model.load_state_dict(torch.load(embedding_path, map_location=device))
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


def feature_aware_loss(
    gen_imgs: torch.Tensor,
    real_imgs: torch.Tensor,
    embedding_net: EmbeddingNet,
    lambda_feat: float = 0.1,
) -> torch.Tensor:
    """Compute feature-aware loss using embedding network."""
    gen_feats = embedding_net(gen_imgs)
    real_feats = embedding_net(real_imgs)
    return F.mse_loss(gen_feats, real_feats) * lambda_feat


def perceptual_loss(
    gen_imgs: torch.Tensor,
    real_imgs: torch.Tensor,
    embedding_net: EmbeddingNet,
    lambda_perceptual: float = 0.1,
) -> torch.Tensor:
    """Compute perceptual loss using intermediate features."""
    # Get intermediate features by calling forward
    gen_features = embedding_net(gen_imgs, return_features=True)
    real_features = embedding_net(real_imgs, return_features=True)
    return F.mse_loss(gen_features, real_features) * lambda_perceptual


def compute_embedding_reward(
    gen_imgs: torch.Tensor,
    real_imgs: torch.Tensor,
    embedding_net: EmbeddingNet,
) -> torch.Tensor:
    """
    Compute reward for generated images using embedding network.
    
    This is the core of DPO (Direct Preference Optimization):
    - We use the pre-trained embedding network as a "reward model"
    - The reward is the negative distance between generated and real image embeddings
    - Higher reward = generated image is more similar to real image in embedding space
    
    This replaces the need for a separate discriminator in some cases.
    """
    gen_embed = embedding_net(gen_imgs)
    real_embed = embedding_net(real_imgs)
    
    # Negative L2 distance as reward (higher = better)
    # We use cosine similarity for stability
    similarity = F.cosine_similarity(gen_embed, real_embed, dim=1)
    return similarity.mean()


def dpo_loss(
    gen_imgs: torch.Tensor,
    real_imgs: torch.Tensor,
    embedding_net: EmbeddingNet,
    beta: float = 0.1,
) -> torch.Tensor:
    """
    Compute DPO (Direct Preference Optimization) loss.
    
    DPO is a simplified RLHF approach that doesn't require:
    - Reinforcement learning algorithms
    - Policy gradient estimation
    - Complex reward modeling
    
    Instead, it uses a preference-based loss:
    - We treat real images as "preferred" responses
    - Generated images are "candidate" responses
    - The embedding network acts as the reward model
    
    The loss encourages the generator to produce images whose embeddings
    are closer to real image embeddings (higher reward).
    
    Args:
        gen_imgs: Generated images [batch, 1, 28, 28]
        real_imgs: Real images [batch, 1, 28, 28]
        embedding_net: Pre-trained embedding network (frozen)
        beta: Temperature parameter for DPO (controls sensitivity)
    
    Returns:
        DPO loss (scalar tensor)
    """
    # Compute rewards for generated and real images
    gen_embed = embedding_net(gen_imgs)
    real_embed = embedding_net(real_imgs)
    
    # Reward is negative squared distance (higher = better)
    # Using cosine similarity for stability
    gen_reward = F.cosine_similarity(gen_embed, real_embed, dim=1)
    
    # DPO loss: maximize gen_reward (minimize -gen_reward)
    # This is equivalent to minimizing negative cosine similarity
    dpo_loss = -gen_reward.mean()
    
    return dpo_loss * beta


def pretrain_discriminator(
    D: ConditionalDiscriminator,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int = 5,
    lr: float = 0.0001,
) -> ConditionalDiscriminator:
    """
    Pre-train discriminator on real images before GAN training.
    
    This helps the discriminator become an "expert" at distinguishing real from fake
    before the generator starts learning to fool it. This stabilizes GAN training.
    
    Args:
        D: Discriminator model to pre-train
        train_loader: DataLoader with real images
        device: Device to train on
        epochs: Number of pre-training epochs
        lr: Learning rate for pre-training
    
    Returns:
        Pre-trained discriminator
    """
    print(f"Pre-training discriminator for {epochs} epochs...")
    optimizer = optim.Adam(D.parameters(), lr=lr)
    D.train()
    
    for epoch in range(epochs):
        total_loss = 0.0
        for i, (imgs, labels) in enumerate(train_loader):
            real_imgs = imgs.to(device)
            labels = labels.to(device)
            batch_size_actual = real_imgs.size(0)
            
            optimizer.zero_grad()
            
            # Real images
            real_imgs_flat = real_imgs.view(real_imgs.size(0), -1)
            real_pred = D(real_imgs_flat, labels)
            real_loss = F.mse_loss(real_pred, torch.ones_like(real_pred))
            
            # Fake images (random noise as "fake" for pre-training)
            z = torch.randn(batch_size_actual, 200).to(device)
            fake_labels = torch.randint(0, 10, (batch_size_actual,)).to(device)
            fake_imgs = torch.randn(batch_size_actual, 784).to(device)  # Random noise as fake
            fake_pred = D(fake_imgs, fake_labels)
            fake_loss = F.mse_loss(fake_pred, torch.zeros_like(fake_pred))
            
            d_loss = real_loss + fake_loss
            d_loss.backward()
            optimizer.step()
            
            total_loss += d_loss.item()
        
        avg_loss = total_loss / len(train_loader)
        print(f"[Pre-train Epoch {epoch+1}/{epochs}] [D loss: {avg_loss:.4f}]")
    
    print("Discriminator pre-training completed!")
    return D


def train_stage2(
    output_dir: str = "./workspace/tmp/mnist_gan_embedding",
    data_dir: str = "./workspace/datasets/MNIST",
    gan_checkpoint: str = "./workspace/tmp/mnist_gan_embedding/logs/gan_cgan/generator_epoch_030.pth",
    embedding_checkpoint: str = "./workspace/tmp/mnist_gan_embedding/logs/embedding/embedding_net.pth",
    latent_dim: int = 200,
    batch_size: int = 128,
    lr: float = 0.0001,
    epochs: int = 10,
    pretrain_discriminator_epochs: int = 5,
    use_feature_loss: bool = True,
    use_perceptual_loss: bool = True,
    use_conditional_embedding: bool = True,
    use_dpo: bool = True,
    lambda_feat: float = 0.1,
    lambda_perceptual: float = 0.1,
    beta_dpo: float = 0.1,
    clearml_project: str = "mnist-gan-embedding",
    clearml_task: Optional[str] = None,
    disable_clearml: bool = False,
):
    """Train Stage 2 GAN with embedding-based improvements."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create output directories
    logs_dir = os.path.join(output_dir, "logs", "gan_stage2")
    generated_dir = os.path.join(output_dir, "generated_stage2")
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(generated_dir, exist_ok=True)

    # Load pre-trained GAN generator
    G = ConditionalGenerator(latent_dim=latent_dim)
    G.load_state_dict(torch.load(gan_checkpoint, map_location=device))
    G.to(device)
    G.train()

    # Load embedding network
    embedding_net = load_embedding_net(embedding_checkpoint, device)

    # Initialize discriminator
    D = ConditionalDiscriminator().to(device)
    optimizer_G = optim.Adam(G.parameters(), lr=lr)
    optimizer_D = optim.Adam(D.parameters(), lr=lr)

    # Load MNIST data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    train_dataset = datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Pre-train discriminator if requested
    if pretrain_discriminator_epochs > 0:
        D = pretrain_discriminator(D, train_loader, device, pretrain_discriminator_epochs, lr)

    # Load MNIST data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    train_dataset = datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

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
        "pretrain_discriminator_epochs": pretrain_discriminator_epochs,
        "use_feature_loss": use_feature_loss,
        "use_perceptual_loss": use_perceptual_loss,
        "use_conditional_embedding": use_conditional_embedding,
        "use_dpo": use_dpo,
        "lambda_feat": lambda_feat,
        "lambda_perceptual": lambda_perceptual,
        "beta_dpo": beta_dpo,
    })

    for epoch in range(epochs):
        for i, (imgs, labels) in enumerate(train_loader):
            real_imgs = imgs.to(device)
            labels = labels.to(device)
            batch_size_actual = real_imgs.size(0)

            # Sample noise
            z = torch.randn(batch_size_actual, latent_dim).to(device)

            # ======================
            # Train Discriminator
            # ======================
            optimizer_D.zero_grad()

            # Real images (flatten for discriminator)
            real_imgs_flat = real_imgs.view(real_imgs.size(0), -1)
            real_pred = D(real_imgs_flat, labels)
            real_loss = F.mse_loss(real_pred, torch.ones_like(real_pred))

            # Fake images
            gen_imgs = G(z, labels).view(-1, 1, 28, 28)  # Reshape to [batch, 1, 28, 28]
            #print(f"DEBUG: gen_imgs shape = {gen_imgs.shape}, real_imgs shape = {real_imgs.shape}")
            fake_pred = D(gen_imgs.detach().view(gen_imgs.size(0), -1), labels)
            fake_loss = F.mse_loss(fake_pred, torch.zeros_like(fake_pred))

            d_loss = real_loss + fake_loss
            d_loss.backward()
            optimizer_D.step()

            # ======================
            # Train Generator
            # ======================
            optimizer_G.zero_grad()

            # Adversarial loss
            gen_pred = D(gen_imgs.view(gen_imgs.size(0), -1), labels)
            adv_loss = F.mse_loss(gen_pred, torch.ones_like(gen_pred))

            # Embedding-based losses
            feat_loss = torch.tensor(0.0).to(device)
            perc_loss = torch.tensor(0.0).to(device)
            dpo_loss_val = torch.tensor(0.0).to(device)  # Renamed to avoid conflict with function

            if use_feature_loss:
                feat_loss = feature_aware_loss(gen_imgs, real_imgs, embedding_net, lambda_feat)

            if use_perceptual_loss:
                perc_loss = perceptual_loss(gen_imgs, real_imgs, embedding_net, lambda_perceptual)

            # DPO loss: use embedding network as reward model
            # DPO replaces the need for a separate discriminator in some cases
            if use_dpo:
                dpo_loss_val = dpo_loss(gen_imgs, real_imgs, embedding_net, beta_dpo)

            # Total generator loss
            # DPO loss encourages generator to produce images closer to real in embedding space
            g_loss = adv_loss + feat_loss + perc_loss + dpo_loss_val
            g_loss.backward()
            optimizer_G.step()

            # Logging
            batches_done = epoch * len(train_loader) + i
            if batches_done % 100 == 0:
                print(
                    f"[Epoch {epoch}/{epochs}] [Batch {i}/{len(train_loader)}] "
                    f"[D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}] "
                    f"[Adv: {adv_loss.item():.4f}] [Feat: {feat_loss.item():.4f}] "
                    f"[Perc: {perc_loss.item():.4f}] [DPO: {dpo_loss_val.item():.4f}]"
                )

                writer.add_scalar("Loss/D", d_loss.item(), batches_done)
                writer.add_scalar("Loss/G", g_loss.item(), batches_done)
                writer.add_scalar("Loss/Adv", adv_loss.item(), batches_done)
                writer.add_scalar("Loss/Feat", feat_loss.item(), batches_done)
                writer.add_scalar("Loss/Perc", perc_loss.item(), batches_done)
                writer.add_scalar("Loss/DPO", dpo_loss_val.item(), batches_done)

        # Save generated images and model
        G.eval()
        with torch.no_grad():
            for digit in range(10):
                z = torch.randn(1, latent_dim).to(device)
                label = torch.tensor([digit]).to(device)
                gen_img = G(z, label)
                gen_img = (gen_img.view(28, 28).cpu().numpy() + 1) / 2 * 255
                gen_img = gen_img.astype("uint8")
                img = Image.fromarray(gen_img, mode="L")
                img.save(os.path.join(generated_dir, f"epoch_{epoch+1:03d}_digit_{digit:02d}.png"))
        G.train()

        # Save model
        torch.save(G.state_dict(), os.path.join(logs_dir, f"generator_epoch_{epoch+1:03d}.pth"))
        torch.save(D.state_dict(), os.path.join(logs_dir, f"discriminator_epoch_{epoch+1:03d}.pth"))
        print(f"Models saved after epoch {epoch+1}")

    writer.close()
    print("Stage 2 training completed!")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Train Stage 2 GAN with embedding improvements")
    parser.add_argument("--output-dir", type=str, default="./workspace/tmp/mnist_gan_embedding",
                        help="Output directory for artifacts")
    parser.add_argument("--data-dir", type=str, default="./workspace/datasets/MNIST",
                        help="Data directory with MNIST")
    parser.add_argument("--gan-checkpoint", type=str,
                        default="./workspace/tmp/mnist_gan_embedding/logs/gan_cgan/generator_epoch_030.pth",
                        help="Path to pre-trained GAN generator checkpoint")
    parser.add_argument("--embedding-checkpoint", type=str,
                        default="./workspace/tmp/mnist_gan_embedding/logs/embedding/embedding_net.pth",
                        help="Path to pre-trained embedding network checkpoint")
    parser.add_argument("--latent-dim", type=int, default=200, help="Latent vector dimension")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--use-feature-loss", action="store_true", default=True,
                        help="Enable feature-aware loss")
    parser.add_argument("--no-feature-loss", action="store_false", dest="use_feature_loss",
                        help="Disable feature-aware loss")
    parser.add_argument("--use-perceptual-loss", action="store_true", default=True,
                        help="Enable perceptual loss")
    parser.add_argument("--no-perceptual-loss", action="store_false", dest="use_perceptual_loss",
                        help="Disable perceptual loss")
    parser.add_argument("--use-conditional-embedding", action="store_true", default=True,
                        help="Enable conditional embedding guidance")
    parser.add_argument("--no-conditional-embedding", action="store_false", dest="use_conditional_embedding",
                        help="Disable conditional embedding guidance")
    parser.add_argument("--use-dpo", action="store_true", default=True,
                        help="Enable DPO (Direct Preference Optimization) loss")
    parser.add_argument("--no-dpo", action="store_false", dest="use_dpo",
                        help="Disable DPO loss")
    parser.add_argument("--lambda-feat", type=float, default=0.1, help="Feature loss weight")
    parser.add_argument("--lambda-perceptual", type=float, default=0.1, help="Perceptual loss weight")
    parser.add_argument("--beta-dpo", type=float, default=0.1, help="DPO temperature parameter")
    parser.add_argument("--pretrain-disc-epochs", type=int, default=5,
                        help="Number of epochs to pre-train discriminator (0 to disable)")

    args = parser.parse_args()

    train_stage2(
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        gan_checkpoint=args.gan_checkpoint,
        embedding_checkpoint=args.embedding_checkpoint,
        latent_dim=args.latent_dim,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        pretrain_discriminator_epochs=args.pretrain_disc_epochs,
        use_feature_loss=args.use_feature_loss,
        use_perceptual_loss=args.use_perceptual_loss,
        use_conditional_embedding=args.use_conditional_embedding,
        use_dpo=args.use_dpo,
        lambda_feat=args.lambda_feat,
        lambda_perceptual=args.lambda_perceptual,
        beta_dpo=args.beta_dpo,
    )


if __name__ == "__main__":
    main()
