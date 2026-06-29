# models/fashion_vqvae.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings=64, embedding_dim=16, commitment_cost=0.25):
        super(VectorQuantizer, self).__init__()
        self._embedding_dim = embedding_dim
        self._num_embeddings = num_embeddings
        
        self._embedding = nn.Embedding(self._num_embeddings, self._embedding_dim)
        self._embedding.weight.data.uniform_(-1.0 / self._num_embeddings, 1.0 / self._num_embeddings)
        self._commitment_cost = commitment_cost

    def forward(self, inputs):
        # Convert inputs from BCHW -> BHWC
        inputs = inputs.permute(0, 2, 3, 1).contiguous()
        input_shape = inputs.shape
        
        # Flatten input to (B*H*W, D)
        flat_input = inputs.view(-1, self._embedding_dim)
        
        # Distance computation with transposed weight matrix matrix multiplication
        distances = (torch.sum(flat_input**2, dim=1, keepdim=True) 
                    + torch.sum(self._embedding.weight**2, dim=1)
                    - 2 * torch.matmul(flat_input, self._embedding.weight.t()))
            
        # Encoding / Tokenization lookup
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self._num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)
        
        # Quantize the latent vectors
        quantized = torch.matmul(encodings, self._embedding.weight).view(input_shape)
        
        # Calculate Losses
        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        q_latent_loss = F.mse_loss(quantized, inputs.detach())
        loss = q_latent_loss + self._commitment_cost * e_latent_loss
        
        # Straight-through estimator
        quantized = inputs + (quantized - inputs).detach()
        
        # Reshape back to BCHW
        quantized = quantized.permute(0, 3, 1, 2).contiguous()
        
        # Reconstruct token grid matching spatial dimensions [B, H, W]
        token_grid = encoding_indices.view(input_shape[0], input_shape[1], input_shape[2])
        
        return loss, quantized, token_grid

class MinimalEncoder(nn.Module):
    def __init__(self, in_channels, num_hiddens, embedding_dim):
        super(MinimalEncoder, self).__init__()
        # Changed to nn.Sequential to perfectly match your saved checkpoint keys!
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=num_hiddens//2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=num_hiddens//2, out_channels=num_hiddens, kernel_size=4, stride=2, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=num_hiddens, out_channels=embedding_dim, kernel_size=3, stride=1, padding=1)
        )

    def forward(self, x):
        return self.conv(x)


class MinimalDecoder(nn.Module):
    def __init__(self, embedding_dim, num_hiddens, out_channels):
        super(MinimalDecoder, self).__init__()
        # Restructured to match the exact layer sequence and shapes from your checkpoint
        self.conv = nn.Sequential(
            # Layer 0: Transpose up from embedding_dim (16) to num_hiddens (64)
            nn.ConvTranspose2d(in_channels=embedding_dim, out_channels=num_hiddens, kernel_size=4, stride=2, padding=1),
            nn.ReLU(True),
            # Layer 2: Transpose up from num_hiddens (64) to num_hiddens//2 (32)
            nn.ConvTranspose2d(in_channels=num_hiddens, out_channels=num_hiddens//2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(True),
            # Layer 4: Standard Conv down from 32 channels to out_channels (1)
            nn.Conv2d(in_channels=num_hiddens//2, out_channels=out_channels, kernel_size=3, stride=1, padding=1)
        )

    def forward(self, x):
        return torch.tanh(self.conv(x))


class VQVAE(nn.Module):
    def __init__(self, in_channels=1, num_hiddens=64, num_embeddings=64, embedding_dim=16, commitment_cost=0.25):
        super(VQVAE, self).__init__()
        
        self.encoder = MinimalEncoder(in_channels, num_hiddens, embedding_dim)
        self.vq = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)
        self.decoder = MinimalDecoder(embedding_dim, num_hiddens, in_channels)
        
    def forward(self, x):
        z = self.encoder(x)
        vq_loss, quantized, token_grid = self.vq(z)
        x_recon = self.decoder(quantized)
        return vq_loss, x_recon, token_grid