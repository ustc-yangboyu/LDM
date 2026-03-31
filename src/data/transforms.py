"""Image transforms for LDM"""

from torchvision import transforms
from PIL import Image
import torch


def preprocess_image(image_path, size=512):
    """
    Preprocess an image for VAE encoding.

    Args:
        image_path: Path to the image file
        size: Target size (default: 512)

    Returns:
        Preprocessed image tensor [1, 3, size, size]
    """
    image = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    return transform(image).unsqueeze(0)


def tensor_to_image(tensor):
    """
    Convert a normalized tensor to PIL Image.

    Args:
        tensor: Input tensor [1, C, H, W] or [C, H, W]

    Returns:
        PIL Image
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    tensor = tensor.cpu().detach()
    tensor = (tensor * 0.5 + 0.5).clamp(0, 1)
    return Image.fromarray((tensor.numpy() * 255).astype('uint8').transpose(1, 2, 0))
