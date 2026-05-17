"""Training script for Embedding network using triplet loss."""

import argparse
import os
from typing import Optional

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms

from .clearml_logger import ClearMLLogger
from .models import EmbeddingNet


def cosine_distance(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    """Compute cosine distance between two tensors."""
    return 1 - torch.nn.functional.cosine_similarity(x1, x2, dim=1)  # type: ignore[call-arg]


def triplet_loss(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    margin: float = 0.5,
) -> torch.Tensor:
    """Compute triplet loss with cosine distance."""
    pos_dist = cosine_distance(anchor, positive)
    neg_dist = cosine_distance(anchor, negative)
    loss = torch.relu((pos_dist - neg_dist) + margin)
    return loss.mean()


def get_triplet_indices(labels: torch.Tensor, batch_idx: int) -> tuple[int | float, int | float]:
    """Get indices for triplet: (anchor, positive, negative)."""
    anchor_label = labels[batch_idx].item()  # type: ignore[assignment]

    # Positive: same class (different from anchor)
    same_class = torch.where(labels == anchor_label)[0]
    if len(same_class) > 1:
        pos_idx = same_class[same_class != batch_idx][0].item()  # type: ignore[assignment]
    else:
        pos_idx = batch_idx  # fallback

    # Negative: different class
    diff_class = torch.where(labels != anchor_label)[0]
    if len(diff_class) > 0:
        neg_idx = diff_class[0].item()  # type: ignore[assignment]
    else:
        neg_idx = batch_idx  # fallback

    return pos_idx, neg_idx


def train_embedding(
    batch_size: int = 128,
    lr: float = 0.0001,
    epochs: int = 20,
    margin: float = 0.5,
    embedding_dim: int = 128,
    output_dir: str = ".",
    data_dir: str = "./data",
    gan_checkpoint: str = "logs/gan_cgan/generator_epoch_30.pth",
    clearml_project: str = "mnist-gan-embedding",
    clearml_task: Optional[str] = None,
    disable_clearml: bool = False,
) -> None:
    """Train embedding network on MNIST using triplet loss."""
    # Paths
    logs_dir = os.path.join(output_dir, "logs", "embedding")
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

    # Model
    embedding_net = EmbeddingNet(embedding_dim=embedding_dim).to(device)
    optimizer = optim.AdamW(embedding_net.parameters(), lr=lr)

    # TensorBoard
    writer = SummaryWriter(logs_dir)

    # ClearML logger
    clearml_logger = ClearMLLogger(
        project_name=clearml_project,
        task_name=clearml_task,
        enabled=not disable_clearml,
    )
    clearml_logger.log_hyperparams({
        "batch_size": batch_size,
        "lr": lr,
        "epochs": epochs,
        "margin": margin,
        "embedding_dim": embedding_dim,
    })

    # Load generator for validation
    from .models import ConditionalGenerator

    G = ConditionalGenerator().to(device)  # type: ignore[assignment]
    if os.path.exists(gan_checkpoint):
        G.load_state_dict(torch.load(gan_checkpoint, map_location=device, weights_only=True))
        G.eval()
        print("Generator loaded for validation")
    else:
        print(f"Generator checkpoint not found at {gan_checkpoint}, skipping validation generation")

    print("Starting embedding training...")
    for epoch in range(epochs):
        embedding_net.train()
        total_loss = 0

        for i, (imgs, labels) in enumerate(dataloader):
            anchor_imgs = imgs.to(device)

            # Build triplets
            positive_indices = []
            negative_indices = []

            for j in range(imgs.size(0)):
                pos_idx, neg_idx = get_triplet_indices(labels, j)
                positive_indices.append(pos_idx)
                negative_indices.append(neg_idx)

            positive_imgs = imgs[positive_indices].to(device)
            negative_imgs = imgs[negative_indices].to(device)

            # Forward pass
            anchor_emb = embedding_net(anchor_imgs)
            positive_emb = embedding_net(positive_imgs)
            negative_emb = embedding_net(negative_imgs)

            # Loss
            loss = triplet_loss(anchor_emb, positive_emb, negative_emb, margin)  # type: ignore[arg-type]

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()  # type: ignore[arg-type]

        # Logging
        avg_loss = total_loss / len(dataloader)  # type: ignore[operator]
        writer.add_scalar("Loss/Triplet", avg_loss, epoch)  # type: ignore[arg-type]
        writer.add_scalar(  # type: ignore[arg-type]
            "Metrics/AvgCosinePos", cosine_distance(anchor_emb, positive_emb).mean().item(), epoch
        )
        writer.add_scalar(  # type: ignore[arg-type]
            "Metrics/AvgCosineNeg", cosine_distance(anchor_emb, negative_emb).mean().item(), epoch
        )
        clearml_logger.log_scalars(
            {
                "Triplet_Loss": avg_loss,  # type: ignore[arg-type]
                "AvgCosinePos": cosine_distance(anchor_emb, positive_emb).mean().item(),
                "AvgCosineNeg": cosine_distance(anchor_emb, negative_emb).mean().item(),
            },
            step=epoch,
        )

        print(f"[Epoch {epoch+1:03d}/{epochs:03d}] [Loss: {avg_loss:.4f}]")

        # Validation: generate images and check embeddings
        embedding_net.eval()
        with torch.no_grad():
            if os.path.exists(gan_checkpoint):
                for digit in range(10):
                    z = torch.randn(1, 200).to(device)
                    label = torch.tensor([digit]).to(device)
                    gen_img = G(z, label)
                    if gen_img.dim() == 2:
                        gen_img = gen_img.view(1, 1, 28, 28)
                    emb = embedding_net(gen_img)
                    writer.add_histogram(f"Embedding/digit_{digit}", emb.cpu(), epoch)
        embedding_net.train()

        # Save checkpoint
        torch.save(  # type: ignore[arg-type]
            embedding_net.state_dict(),
            os.path.join(logs_dir, f"embedding_net_epoch_{epoch+1:03d}.pth"),
        )

    # Final save
    torch.save(embedding_net.state_dict(), os.path.join(logs_dir, "embedding_net.pth"))  # type: ignore[arg-type]
    writer.close()
    clearml_logger.finish()
    print("Training complete. Model saved to", os.path.join(logs_dir, "embedding_net.pth"))


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Train Embedding network on MNIST using triplet loss")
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
        "--batch-size", type=int, default=128, help="Batch size (default: 128)"
    )
    parser.add_argument(
        "--lr", type=float, default=0.0001, help="Learning rate (default: 0.0001)"
    )
    parser.add_argument(
        "--epochs", type=int, default=20, help="Number of epochs (default: 20)"
    )
    parser.add_argument(
        "--margin", type=float, default=0.5, help="Triplet loss margin (default: 0.5)"
    )
    parser.add_argument(
        "--embedding-dim", type=int, default=128, help="Embedding dimension (default: 128)"
    )
    parser.add_argument(
        "--gan-checkpoint",
        type=str,
        default="./workspace/tmp/mnist_gan_embedding/logs/gan_cgan/generator_epoch_30.pth",
        help="Path to GAN checkpoint (default: ./workspace/tmp/mnist_gan_embedding/logs/gan_cgan/generator_epoch_30.pth)",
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

    train_embedding(
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        margin=args.margin,
        embedding_dim=args.embedding_dim,
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        gan_checkpoint=args.gan_checkpoint,
        clearml_project=args.clearml_project,
        clearml_task=args.clearml_task,
        disable_clearml=args.disable_clearml,
    )


if __name__ == "__main__":
    main()
