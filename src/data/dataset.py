"""Dataset handling for LDM"""

import os
import glob
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm

from .transforms import preprocess_image
from ..model.diffusion import LATENT_SCALE


class LatentDataset(Dataset):
    """
    Dataset for latent representations.

    Args:
        image_dir: Directory containing images
        vae_model: Pre-loaded VAE model
        save_dir: Directory to save/load cached latents (default: "latent_img")
    """

    def __init__(self, image_dir, vae_model, save_dir="latent_img"):
        self.vae = vae_model
        self.image_paths = glob.glob(os.path.join(image_dir, "*.[jp][pn]g"))
        self.latent_save_path = os.path.join(save_dir, "latents.pt")

        if os.path.exists(self.latent_save_path):
            self.latents = torch.load(self.latent_save_path)
            print(f"Loaded {len(self.latents)} latents from {self.latent_save_path}")
        else:
            self.latents = []
            print(f"No cached latents found. Encoding {len(self.image_paths)} images...")

            for img_path in tqdm(self.image_paths):
                img_tensor = preprocess_image(img_path)
                with torch.no_grad():
                    latent = self.vae.encode(img_tensor).latent_dist.sample()
                    latent = latent * LATENT_SCALE
                    self.latents.append(latent)

            self.latents = torch.cat(self.latents, dim=0)
            print(f"Encoded {len(self.latents)} latent samples")

            os.makedirs(save_dir, exist_ok=True)
            torch.save(self.latents, self.latent_save_path)
            print(f"Saved latents to {self.latent_save_path}")

    def __len__(self):
        return len(self.latents)

    def __getitem__(self, idx):
        return {"latent": self.latents[idx], "idx": idx}


def create_data_loaders(image_dir, vae_model, batch_size=5, test_split=0.015, num_workers=0):
    """
    Create train and test data loaders.

    Args:
        image_dir: Directory containing images
        vae_model: Pre-loaded VAE model
        batch_size: Batch size (default: 5)
        test_split: Fraction of data for testing (default: 0.015)
        num_workers: Number of data loading workers (default: 0)

    Returns:
        (train_loader, test_loader)
    """
    full_dataset = LatentDataset(image_dir, vae_model)
    test_size = int(len(full_dataset) * test_split)
    train_size = len(full_dataset) - test_size

    train_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    print(f"Data loaders created: {train_size} train samples, {test_size} test samples")
    return train_loader, test_loader
