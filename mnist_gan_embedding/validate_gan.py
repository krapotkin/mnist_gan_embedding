"""Validation module for GAN using embedding network."""

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .models import ConditionalGenerator, EmbeddingNet


class ValidateMnistGan:
    """Class for validating GAN models using embedding network.

    This class provides methods to evaluate GAN quality by comparing
    generated image embeddings with real image embeddings.
    """

    def __init__(
        self,
        gan_checkpoint: str,
        embedding_checkpoint: str,
        device: Optional[torch.device] = None,
    ):
        """Initialize the validator.

        Args:
            gan_checkpoint: Path to trained GAN generator checkpoint
            embedding_checkpoint: Path to trained embedding network checkpoint
            device: PyTorch device (default: cuda if available, else cpu)
        """
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gan_checkpoint = gan_checkpoint
        self.embedding_checkpoint = embedding_checkpoint

        # Load models
        self.generator = self._load_generator()
        self.embedding_net = self._load_embedding_net()

    def _load_generator(self) -> ConditionalGenerator:
        """Load and return the GAN generator."""
        generator = ConditionalGenerator().to(self.device)
        generator.load_state_dict(
            torch.load(self.gan_checkpoint, map_location=self.device, weights_only=True)
        )
        generator.eval()
        return generator

    def _load_embedding_net(self) -> EmbeddingNet:
        """Load and return the embedding network."""
        embedding_net = EmbeddingNet().to(self.device)
        embedding_net.load_state_dict(
            torch.load(self.embedding_checkpoint, map_location=self.device, weights_only=True)
        )
        embedding_net.eval()
        return embedding_net

    def load_real_embeddings(
        self,
        data_dir: str,
        num_samples: int = 100,
        num_classes: int = 10,
    ) -> Tuple[Dict[int, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Load real MNIST embeddings.

        Args:
            data_dir: Path to MNIST data directory
            num_samples: Number of samples per class to load
            num_classes: Number of classes (default: 10)

        Returns:
            Tuple of (embeddings_dict, all_embeddings, all_labels)
        """
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        dataset = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
        dataloader = DataLoader(dataset, batch_size=num_samples, shuffle=True)

        # Collect real embeddings per class
        real_embeddings: Dict[int, List[torch.Tensor]] = {i: [] for i in range(num_classes)}

        for imgs, labels in dataloader:
            imgs = imgs.to(self.device)
            with torch.no_grad():
                embeddings = self.embedding_net(imgs)

            for i, (img_emb, label) in enumerate(zip(embeddings, labels)):
                if len(real_embeddings[label.item()]) < num_samples:
                    real_embeddings[label.item()].append(img_emb.cpu())

            if all(len(emb) >= num_samples for emb in real_embeddings.values()):
                break

        # Convert to tensors
        real_embeddings = {c: torch.stack(emb_list) for c, emb_list in real_embeddings.items()}

        # Compute all embeddings and labels
        all_embeddings = torch.cat([real_embeddings[c] for c in range(num_classes)])
        all_labels = torch.cat([torch.full((len(real_embeddings[c]),), c) for c in range(num_classes)])

        return real_embeddings, all_embeddings, all_labels

    def generate_embeddings(
        self,
        num_samples_per_class: int = 10,
        num_classes: int = 10,
    ) -> Dict[int, torch.Tensor]:
        """Generate embeddings for generated images.

        Args:
            num_samples_per_class: Number of samples to generate per class
            num_classes: Number of classes (default: 10)

        Returns:
            Dictionary mapping class to embeddings tensor
        """
        generated_embeddings: Dict[int, List[torch.Tensor]] = {i: [] for i in range(num_classes)}

        with torch.no_grad():
            for digit in range(num_classes):
                for _ in range(num_samples_per_class):
                    z = torch.randn(1, 200).to(self.device)
                    label = torch.tensor([digit]).to(self.device)
                    gen_img = self.generator(z, label)

                    # Ensure correct shape
                    if gen_img.dim() == 2:
                        gen_img = gen_img.view(1, 1, 28, 28)

                    gen_emb = self.embedding_net(gen_img)
                    generated_embeddings[digit].append(gen_emb.cpu())

        # Convert to tensors
        return {c: torch.stack(emb_list) for c, emb_list in generated_embeddings.items()}

    def compute_centroid_similarity(
        self,
        generated_embeddings: Dict[int, torch.Tensor],
        real_embeddings: Dict[int, torch.Tensor],
    ) -> float:
        """Compute average cosine similarity to class centroids.

        Args:
            generated_embeddings: Generated embeddings per class
            real_embeddings: Real embeddings per class

        Returns:
            Average cosine similarity (higher is better)
        """
        # Compute centroids
        centroids = torch.cat([real_embeddings[c].mean(dim=0, keepdim=True) for c in range(10)])

        similarities = []
        for digit in range(10):
            gen_embs = generated_embeddings[digit]
            centroid = centroids[digit:digit+1]
            sims = torch.nn.functional.cosine_similarity(gen_embs, centroid)
            similarities.extend(sims.tolist())

        return np.mean(similarities)

    def compute_nearest_distance(
        self,
        generated_embeddings: Dict[int, torch.Tensor],
        real_embeddings: Dict[int, torch.Tensor],
    ) -> float:
        """Compute average distance to nearest real embedding.

        Args:
            generated_embeddings: Generated embeddings per class
            real_embeddings: Real embeddings per class

        Returns:
            Average nearest distance (lower is better)
        """
        distances = []

        for digit in range(10):
            gen_embs = generated_embeddings[digit]
            real_embs = real_embeddings[digit]

            for gen_emb in gen_embs:
                dists = 1 - torch.nn.functional.cosine_similarity(
                    gen_emb.unsqueeze(0), real_embs
                )
                nearest_dist = dists.min().item()
                distances.append(nearest_dist)

        return np.mean(distances)

    def compute_class_separation(
        self,
        generated_embeddings: Dict[int, torch.Tensor],
        real_embeddings: Dict[int, torch.Tensor],
    ) -> Tuple[float, float, float]:
        """Compute class separation metrics.

        Args:
            generated_embeddings: Generated embeddings per class
            real_embeddings: Real embeddings per class

        Returns:
            Tuple of (intra_class_dist, inter_class_dist, separation_score)
        """
        intra_class_distances = []
        inter_class_distances = []

        for digit in range(10):
            gen_embs = generated_embeddings[digit]
            real_embs = real_embeddings[digit]

            # Intra-class: generated vs real of same class
            for gen_emb in gen_embs:
                dists = 1 - torch.nn.functional.cosine_similarity(
                    gen_emb.unsqueeze(0), real_embs
                )
                intra_class_distances.append(dists.mean().item())

            # Inter-class: generated vs real of different classes
            for other_digit in range(10):
                if other_digit != digit:
                    other_real_embs = real_embeddings[other_digit]
                    for gen_emb in gen_embs:
                        dists = 1 - torch.nn.functional.cosine_similarity(
                            gen_emb.unsqueeze(0), other_real_embs
                        )
                        inter_class_distances.append(dists.mean().item())

        intra_class_dist = np.mean(intra_class_distances)
        inter_class_dist = np.mean(inter_class_distances)
        separation_score = inter_class_dist - intra_class_dist

        return intra_class_dist, inter_class_dist, separation_score

    def compute_embedding_coverage(
        self,
        generated_embeddings: Dict[int, torch.Tensor],
        real_embeddings: Dict[int, torch.Tensor],
    ) -> float:
        """Compute embedding coverage score.

        Args:
            generated_embeddings: Generated embeddings per class
            real_embeddings: Real embeddings per class

        Returns:
            Coverage score (higher is better)
        """
        coverage_scores = []

        for digit in range(10):
            gen_embs = generated_embeddings[digit]
            real_embs = real_embeddings[digit]

            # For each real embedding, find nearest generated
            for real_emb in real_embs:
                dists = 1 - torch.nn.functional.cosine_similarity(
                    real_emb.unsqueeze(0), gen_embs
                )
                nearest_dist = dists.min().item()
                coverage_scores.append(1 - nearest_dist)  # Higher is better

        return np.mean(coverage_scores)

    def compute_overall_score(
        self,
        centroid_similarity: float,
        nearest_distance: float,
        class_separation_score: float,
        embedding_coverage: float,
    ) -> float:
        """Compute overall GAN embedding score.

        Args:
            centroid_similarity: Average centroid similarity
            nearest_distance: Average nearest distance
            class_separation_score: Class separation score
            embedding_coverage: Embedding coverage score

        Returns:
            Overall score (higher is better)
        """
        return (
            0.3 * centroid_similarity +
            0.3 * (1 - nearest_distance) +
            0.2 * class_separation_score +
            0.2 * embedding_coverage
        )

    def validate(
        self,
        data_dir: str,
        num_samples_per_class: int = 10,
        num_real_samples: int = 100,
        print_results: bool = True,
    ) -> Dict[str, float]:
        """Run full validation pipeline.

        Args:
            data_dir: Path to MNIST data directory
            num_samples_per_class: Number of generated samples per class
            num_real_samples: Number of real samples to load per class
            print_results: Whether to print results to console

        Returns:
            Dictionary of all validation metrics
        """
        # Load real embeddings
        real_embeddings, _, _ = self.load_real_embeddings(
            data_dir=data_dir,
            num_samples=num_real_samples,
        )

        # Generate embeddings
        generated_embeddings = self.generate_embeddings(
            num_samples_per_class=num_samples_per_class,
        )

        # Compute metrics
        centroid_similarity = self.compute_centroid_similarity(
            generated_embeddings, real_embeddings
        )

        nearest_distance = self.compute_nearest_distance(
            generated_embeddings, real_embeddings
        )

        intra_class_dist, inter_class_dist, class_separation_score = self.compute_class_separation(
            generated_embeddings, real_embeddings
        )

        embedding_coverage = self.compute_embedding_coverage(
            generated_embeddings, real_embeddings
        )

        overall_score = self.compute_overall_score(
            centroid_similarity,
            nearest_distance,
            class_separation_score,
            embedding_coverage,
        )

        # Compile metrics
        metrics = {
            "avg_centroid_similarity": float(centroid_similarity),
            "avg_nearest_distance": float(nearest_distance),
            "intra_class_distance": float(intra_class_dist),
            "inter_class_distance": float(inter_class_dist),
            "class_separation_score": float(class_separation_score),
            "embedding_coverage": float(embedding_coverage),
            "overall_gan_embedding_score": float(overall_score),
        }

        # Print results
        if print_results:
            self._print_summary(metrics)

        return metrics

    def _print_summary(self, metrics: Dict[str, float]) -> None:
        """Print validation summary to console."""
        print("\n" + "="*60)
        print("GAN VALIDATION SUMMARY")
        print("="*60)
        print(f"Centroid Similarity:      {metrics['avg_centroid_similarity']:.4f} (higher is better)")
        print(f"Nearest Distance:         {metrics['avg_nearest_distance']:.4f} (lower is better)")
        print(f"Intra-class Distance:     {metrics['intra_class_distance']:.4f}")
        print(f"Inter-class Distance:     {metrics['inter_class_distance']:.4f}")
        print(f"Class Separation Score:   {metrics['class_separation_score']:.4f} (higher is better)")
        print(f"Embedding Coverage:       {metrics['embedding_coverage']:.4f} (higher is better)")
        print(f"Overall Score:            {metrics['overall_gan_embedding_score']:.4f} (higher is better)")
        print("="*60)

    def save_metrics(
        self,
        metrics: Dict[str, float],
        output_dir: str,
        filename: str = "gan_validation_metrics.json",
    ) -> str:
        """Save metrics to JSON file.

        Args:
            metrics: Dictionary of metrics
            output_dir: Output directory path
            filename: Filename for metrics JSON

        Returns:
            Path to saved file
        """
        results_dir = os.path.join(output_dir, "validation")
        os.makedirs(results_dir, exist_ok=True)

        metrics_file = os.path.join(results_dir, filename)
        with open(metrics_file, "w") as f:
            json.dump(metrics, f, indent=2)

        return metrics_file


def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Validate GAN using embedding network")
    parser.add_argument(
        "--gan-checkpoint",
        type=str,
        required=True,
        help="Path to trained GAN generator checkpoint",
    )
    parser.add_argument(
        "--embedding-checkpoint",
        type=str,
        required=True,
        help="Path to trained embedding network checkpoint",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./workspace/datasets/MNIST",
        help="Path to MNIST data directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./workspace/tmp/mnist_gan_embedding",
        help="Path to output directory",
    )
    parser.add_argument(
        "--num-samples-per-class",
        type=int,
        default=10,
        help="Number of generated samples per class",
    )
    parser.add_argument(
        "--num-real-samples",
        type=int,
        default=100,
        help="Number of real samples to use for comparison",
    )

    args = parser.parse_args()

    # Create validator
    print(f"Using device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
    print("Loading models...")

    validator = ValidateMnistGan(
        gan_checkpoint=args.gan_checkpoint,
        embedding_checkpoint=args.embedding_checkpoint,
    )

    print("Models loaded successfully.")

    # Run validation
    metrics = validator.validate(
        data_dir=args.data_dir,
        num_samples_per_class=args.num_samples_per_class,
        num_real_samples=args.num_real_samples,
        print_results=True,
    )

    # Save metrics
    metrics_file = validator.save_metrics(metrics, args.output_dir)
    print(f"\nMetrics saved to {metrics_file}")


if __name__ == "__main__":
    main()
