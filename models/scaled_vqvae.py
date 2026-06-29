# models/scaled_vqvae.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings=256, embedding_dim=64, commitment_cost=0.25):
        super(VectorQuantizer, self).__init__()
        self._embedding_dim = embedding_dim
        self._num_embeddings = num_embeddings
        
        self._embedding = nn.Embedding(self._num_embeddings, self._embedding_dim)
        self._embedding.weight.data.uniform_(-1.0 / self._num_embeddings, 1.0 / self._num_embeddings)
        self._commitment_cost = commitment_cost

    def forward(self, inputs):
        inputs = inputs.permute(0, 2, 3, 1).contiguous()
        input_shape = inputs.shape
        flat_input = inputs.view(-1, self._embedding_dim)
        
        distances = (torch.sum(flat_input**2, dim=1, keepdim=True) 
                    + torch.sum(self._embedding.weight**2, dim=1)
                    - 2 * torch.matmul(flat_input, self._embedding.weight.t()))
            
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self._num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)
        
        quantized = torch.matmul(encodings, self._embedding.weight).view(input_shape)
        
        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        q_latent_loss = F.mse_loss(quantized, inputs.detach())
        loss = q_latent_loss + self._commitment_cost * e_latent_loss
        
        quantized = inputs + (quantized - inputs).detach()
        quantized = quantized.permute(0, 3, 1, 2).contiguous()
        token_grid = encoding_indices.view(input_shape[0], input_shape[1], input_shape[2])
        
        return loss, quantized, token_grid


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, num_hiddens, num_residual_hiddens):
        super(ResidualBlock, self).__init__()
        self._block = nn.Sequential(
            nn.ReLU(True),
            nn.Conv2d(in_channels=in_channels, out_channels=num_residual_hiddens, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(True),
            nn.Conv2d(in_channels=num_residual_hiddens, out_channels=num_hiddens, kernel_size=1, stride=1, bias=False)
        )
    def forward(self, x):
        return x + self._block(x)


class UpgradedEncoder(nn.Module):
    def __init__(self, in_channels, num_hiddens, num_residual_layers, num_residual_hiddens, embedding_dim):
        super(UpgradedEncoder, self).__init__()
        self._conv_1 = nn.Conv2d(in_channels=in_channels, out_channels=num_hiddens//2, kernel_size=4, stride=2, padding=1)
        self._conv_2 = nn.Conv2d(in_channels=num_hiddens//2, out_channels=num_hiddens, kernel_size=4, stride=2, padding=1)
        self._conv_3 = nn.Conv2d(in_channels=num_hiddens, out_channels=num_hiddens, kernel_size=3, stride=1, padding=1)
        
        self._residual_layers = nn.ModuleList([
            ResidualBlock(num_hiddens, num_hiddens, num_residual_hiddens) for _ in range(num_residual_layers)
        ])
        self._pre_vq_conv = nn.Conv2d(in_channels=num_hiddens, out_channels=embedding_dim, kernel_size=1, stride=1)

    def forward(self, x):
        x = F.relu(self._conv_1(x))
        x = F.relu(self._conv_2(x))
        x = self._conv_3(x)
        for layer in self._residual_layers:
            x = layer(x)
        return self._pre_vq_conv(x)


class UpgradedDecoder(nn.Module):
    def __init__(self, in_channels, num_hiddens, num_residual_layers, num_residual_hiddens, out_channels):
        super(UpgradedDecoder, self).__init__()
        self._pre_vq_conv = nn.Conv2d(in_channels=in_channels, out_channels=num_hiddens, kernel_size=1, stride=1)
        
        self._residual_layers = nn.ModuleList([
            ResidualBlock(num_hiddens, num_hiddens, num_residual_hiddens) for _ in range(num_residual_layers)
        ])
        self._conv_trans_1 = nn.ConvTranspose2d(in_channels=num_hiddens, out_channels=num_hiddens//2, kernel_size=4, stride=2, padding=1)
        self._conv_trans_2 = nn.ConvTranspose2d(in_channels=num_hiddens//2, out_channels=out_channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        x = self._pre_vq_conv(x)
        for layer in self._residual_layers:
            x = layer(x)
        x = F.relu(self._conv_trans_1(x))
        return torch.tanh(self._conv_trans_2(x))


class ScaledVQVAE(nn.Module):
    def __init__(self, in_channels=3, num_hiddens=128, num_residual_layers=2, 
                 num_residual_hiddens=32, num_embeddings=256, embedding_dim=64, commitment_cost=0.25):
        super(ScaledVQVAE, self).__init__()
        
        # Hyperparameters are now dynamically bound to instance initialization!
        self.encoder = UpgradedEncoder(in_channels, num_hiddens, num_residual_layers, num_residual_hiddens, embedding_dim)
        self.vq = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)
        self.decoder = UpgradedDecoder(embedding_dim, num_hiddens, num_residual_layers, num_residual_hiddens, in_channels)
        
    def forward(self, x):
        z = self.encoder(x)
        vq_loss, quantized, token_grid = self.vq(z)
        x_recon = self.decoder(quantized)
        return vq_loss, x_recon, token_grid