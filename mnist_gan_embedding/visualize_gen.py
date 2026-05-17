"""Visualize embeddings from generated MNIST images."""

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE

from .models import ConditionalGenerator, EmbeddingNet


def visualize_gen_embeddings(
    embedding_path: str = "logs/embedding/embedding_net.pth",
    generator_path: str = "logs/gan_cgan/generator_epoch_30.pth",
    output_path: str = "logs/embedding/tsne_gen_visualization.png",
    n_samples: int = 5000,
    tsne_samples: int = 2000,
    tsne_iter: int = 300,
    latent_dim: int = 200,
    num_classes: int = 10,
) -> None:
    """Visualize embeddings of generated images using t-SNE."""
    # Device
    device = torch.device("cpu")

    # Models
    embedding_net = EmbeddingNet().to(device)
    embedding_net.load_state_dict(
        torch.load(embedding_path, map_location=device, weights_only=True)
    )
    embedding_net.eval()

    G = ConditionalGenerator(latent_dim=latent_dim, num_classes=num_classes).to(device)
    G.load_state_dict(torch.load(generator_path, map_location=device, weights_only=True))
    G.eval()

    print("Generating images...")
    batch_size = 128
    num_batches = n_samples // batch_size

    embeddings = []
    labels_list = []

    with torch.no_grad():
        for _ in range(num_batches):
            z = torch.randn(batch_size, latent_dim).to(device)
            labels = torch.randint(0, num_classes, (batch_size,)).to(device)
            gen_imgs = G(z, labels)

            # Ensure correct shape [B, 1, 28, 28]
            if gen_imgs.dim() == 2:
                gen_imgs = gen_imgs.view(-1, 1, 28, 28)

            emb = embedding_net(gen_imgs)
            embeddings.append(emb.cpu().numpy())
            labels_list.append(labels.cpu().numpy())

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
    plt.title("Generated MNIST Embeddings (t-SNE)")
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Visualization saved to {output_path}")


def main():
    """CLI entry point."""
    visualize_gen_embeddings()


if __name__ == "__main__":
    main()
