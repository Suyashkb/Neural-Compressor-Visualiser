# config.py
from models.fashion_vqvae import VQVAE
from models.scaled_vqvae import ScaledVQVAE

DATASET_CONFIGS = {
    "Fashion-MNIST": {
        "model_class": VQVAE,
        "weights_path": "weights/vqvae_fashion.pth",
        "data_path": "data/fashion_eval_data.npz",
        "in_channels": 1,
        "latent_dim": (7, 7),
        "is_rgb": False
    },
    "CIFAR-10 (RGB)": {
        "model_class": ScaledVQVAE,
        "weights_path": "weights/vqvae_cifar.pth",
        "data_path": "data/streamlit_eval_data.npz",
        "in_channels": 3,
        "latent_dim": (8, 8),
        "is_rgb": True
    }
}