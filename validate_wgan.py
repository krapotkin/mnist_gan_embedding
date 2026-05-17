import torch
import numpy as np
from mnist_gan_embedding.validate_gan import ValidateMnistGan
from mnist_gan_embedding.train_wgan_gp import Generator
from typing import Dict

class WGANValidator(ValidateMnistGan):
    def _load_generator(self):
        print("Loading WGAN-GP Generator architecture...")
        # WGAN-GP uses latent_dim=100 by default
        generator = Generator(latent_dim=100) 
        state_dict = torch.load(self.gan_checkpoint, map_location=self.device, weights_only=True)
        generator.load_state_dict(state_dict)
        generator.to(self.device)
        generator.eval()
        self.latent_dim = 100
        return generator

    def generate_embeddings(
        self,
        num_samples_per_class: int = 10,
        num_classes: int = 10,
    ) -> Dict[int, torch.Tensor]:
        """Override to use correct latent_dim (100 instead of 200)."""
        generated_embeddings = {i: [] for i in range(num_classes)}

        with torch.no_grad():
            for digit in range(num_classes):
                for _ in range(num_samples_per_class):
                    # Use self.latent_dim (100) instead of hardcoded 200
                    z = torch.randn(1, self.latent_dim).to(self.device)
                    label = torch.tensor([digit]).to(self.device)
                    gen_img = self.generator(z, label)

                    # Ensure correct shape
                    if gen_img.dim() == 2:
                        gen_img = gen_img.view(1, 1, 28, 28)

                    gen_emb = self.embedding_net(gen_img)
                    generated_embeddings[digit].append(gen_emb.cpu())

        return {c: torch.stack(emb_list) for c, emb_list in generated_embeddings.items()}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gan-checkpoint", type=str, required=True)
    parser.add_argument("--embedding-checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="workspace/tmp/mnist_gan_embedding")
    parser.add_argument("--num-samples-per-class", type=int, default=50)
    parser.add_argument("--num-real-samples", type=int, default=500)
    args = parser.parse_args()

    validator = WGANValidator(
        gan_checkpoint=args.gan_checkpoint,
        embedding_checkpoint=args.embedding_checkpoint,
    )
    
    print("Starting WGAN-GP Validation (Latent Dim: 100)...")
    metrics = validator.validate(
        data_dir="workspace/datasets/MNIST", 
        num_samples_per_class=args.num_samples_per_class,
        num_real_samples=args.num_real_samples
    )
    print("\n============================================================")
    print("WGAN-GP VALIDATION RESULTS")
    print("============================================================")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    print("============================================================")
    validator.save_metrics(metrics, output_dir=args.output_dir)
