# src/pipeline.py
import torch
import numpy as np

def load_model_on_cpu(config):
    """Instantiates the correct architecture with its dynamic parameter map."""
    # PASS the structural parameters directly into the class constructor!
    if config["is_rgb"]:
        model = config["model_class"](
            in_channels=config["in_channels"],
            num_hiddens=128,
            num_residual_layers=2,
            num_residual_hiddens=32,
            num_embeddings=256,
            embedding_dim=64
        )
    else:
        model = config["model_class"](
            in_channels=config["in_channels"],
            num_hiddens=64,
            num_embeddings=64,
            embedding_dim=16
        )
        
    state_dict = torch.load(config["weights_path"], map_location=torch.device('cpu'))
    model.load_state_dict(state_dict)
    model.eval()
    return model

def run_inference(model, img_array, config):
    """
    Accepts standard image arrays, processes them through the VQ-VAE,
    and outputs clean arrays ready for Streamlit rendering.
    """
    # 1. Adapt input shape safely from numpy to PyTorch 4D [B, C, H, W]
    if not config["is_rgb"]:
        if len(img_array.shape) == 3:
            img_array = img_array.squeeze()
        img_tensor = torch.tensor(img_array, dtype=torch.float32).unsqueeze(0).unsqueeze(0) # [1, 1, 28, 28]
    else:
        # Handle CIFAR matrix shape variations
        if img_array.shape[0] == 3: 
            img_tensor = torch.tensor(img_array, dtype=torch.float32).unsqueeze(0) # [1, 3, 32, 32]
        else:
            img_tensor = torch.tensor(img_array, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) # [1, 3, 32, 32]
        
    # 2. Normalize range to [-1, 1]
    img_tensor = (img_tensor - 0.5) / 0.5
    
    with torch.no_grad():
        z = model.encoder(img_tensor)
        _, quantized, token_grid = model.vq(z)
        recon_tensor = model.decoder(quantized)
        
    # 3. Format output back to rendering space
    if not config["is_rgb"]:
        recon_img = recon_tensor.squeeze().cpu().numpy()
    else:
        recon_img = recon_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        
    recon_img = np.clip((recon_img * 0.5) + 0.5, 0.0, 1.0)
    latent_tokens = token_grid.squeeze(0).cpu().numpy()
    
    return latent_tokens, recon_img