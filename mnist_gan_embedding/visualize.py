"""Visualize embeddings from real MNIST data."""

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .models import EmbeddingNet


def visualize_embeddings(
    model_path: str = "logs/embedding/embedding_net.pth",
    output_path: str = "logs/embedding/tsne_visualization.png",
    n_samples: int = 5000,
    tsne_samples: int = 2000,
    tsne_iter: int = 300,
) -> None:
    """Visualize MNIST embeddings using t-SNE."""
    # Device
    device = torch.device("cpu")

    # Model
    embedding_net = EmbeddingNet().to(device)
    embedding_net.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    embedding_net.eval()

    # Data
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)

    # Subsample for faster t-SNE
    indices = torch.randperm(len(dataset))[:n_samples].tolist()  # type: ignore[arg-type]
    subset = torch.utils.data.Subset(dataset, indices)  # type: ignore[arg-type]
    dataloader = DataLoader(subset, batch_size=128, shuffle=False)

    # Extract embeddings
    embeddings = []
    labels_list = []

    with torch.no_grad():
        for imgs, labels in dataloader:
            emb = embedding_net(imgs.to(device))
            embeddings.append(emb.cpu().numpy())
            labels_list.append(labels.numpy())

    embeddings = np.vstack(embeddings)  # type: ignore[arg-type]
    labels = np.concatenate(labels_list)  # type: ignore[arg-type]

    # t-SNE
    print("Running t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, max_iter=tsne_iter)
    indices_sample = np.random.choice(len(embeddings), tsne_samples, replace=False)
    embeddings_2d = tsne.fit_transform(embeddings[indices_sample])
    labels_sample = labels[indices_sample]

    # Plot
    plt.figure(figsize=(12, 10))
    scatter = plt.scatter(
        embeddings_2d[:, 0], embeddings_2d[:, 1], c=labels_sample, cmap="tab10", s=10, alpha=0.7
    )
    plt.colorbar(scatter, ticks=range(10), label="Digit")
    plt.title("MNIST Embeddings (t-SNE)")
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Visualization saved to {output_path}")


def main():
    """CLI entry point."""
    visualize_embeddings()


if __name__ == "__main__":
    main()
