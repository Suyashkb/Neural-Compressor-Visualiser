# Neural Compression Visualizer: Discrete Latent Spaces via VQ-VAE

An interactive, end-to-end computer vision workspace that demonstrates Vector Quantized Variational Autoencoders (VQ-VAEs). This project implements clean, modular architectures trained from scratch on Fashion-MNIST (Grayscale) and CIFAR-10 (RGB), decoupling complex tensor pipelines from a highly polished, interactive Streamlit frontend.

The system showcases how continuous high-dimensional imagery can be compressed down into a tight bottleneck of discrete, integers-only codebook maps, and decoded flawlessly back into image space.

---

## Interactive UI Features

* Polymorphic Architecture Selection: Seamlessly hot-swap weights and pipelines between a minimal grayscale VQ-VAE (Fashion-MNIST) and an upgraded, deeper residual RGB VQ-VAE (CIFAR-10) directly via a sidebar selector.
* Dual-Input Mode Pipeline: Fully operational using preloaded evaluation matrices or dynamically accepting custom user-uploaded .png/.jpg imagery.
* Real-time Image Normalization & Fitting: Automatically crops custom uploads to square matrices and resamples them via anti-aliasing filters down to native input spaces (28x28 or 32x32).
* Crisp Grid Presentation: Enforces pixel-perfect, nearest-neighbor web rendering, converting low-resolution tensor shapes into sharp, scannable pixel-art visuals for clear token map evaluations.
* Live Quantization Analytics: Displays real-time calculations detailing the structural dimensions of the latent grid along with theoretical data compression ratios.

---

## Project Architecture Layout

The codebase relies on a production-ready software structure that completely decouples model definitions, file structures, operations pipelines, and UI layouts:

neural-compression-visualizer/
│
├── app.py                      # Main Streamlit UI layout & entry point
├── config.py                   # Central decoupled dataset & metadata mappings
│
├── models/                     # Native model architectures (Blueprints Only)
│   ├── __init__.py
│   ├── fashion_vqvae.py        # Grayscale Minimal VQ-VAE (Sequential tracking)
│   └── scaled_vqvae.py         # Advanced RGB VQ-VAE with deep residual stacks
│
├── weights/                    # Isolated local checkpoint storage (.pth bins)
│   ├── vqvae_fashion.pth
│   └── vqvae_cifar.pth
│
├── data/                       # Pre-processed localized evaluation payloads
│   ├── fashion_eval_data.npz
│   └── streamlit_eval_data.npz
│
├── src/                        # Core algorithmic pipeline processing utilities
│   ├── __init__.py
│   └── pipeline.py             # Hardware mappings, channel permutations, inference blocks
│
├── notebooks/                  # Reproducibility files for training verification
│   ├── 01_fashion_mnist_train.ipynb
│   └── 02_cifar10_train.ipynb
│
├── .gitignore                  # Prevents repository cluttering
└── requirements.txt            # Explicit dependency locking specifications

---

## Low-Level Technical Deep-Dive

### 1. Vector Quantization Mechanics
Unlike standard VAEs that map inputs to continuous Gaussian distributions using the reparameterization trick, the VQ-VAE establishes a discrete embedding space. The dictionary matrix (Codebook) consists of K distinct D-dimensional continuous vectors.

Given an encoder output vector z_e(x) at a specific spatial coordinate (i, j), vector quantization clamps that continuous coordinate to its closest codebook vocabulary counter-entry using Euclidean distance minimizing logic.

Because the argmin operation is fundamentally non-differentiable (zero gradient everywhere), backpropagation is unlocked using a Straight-Through Estimator (STE). The gradients are simply copied directly from the decoder to the encoder input:

# Straight-Through Gradient Routing Implementation
quantized = inputs + (quantized - inputs).detach()

### 2. Loss Optimization Objective
The networks optimize a composite three-part loss framework designed to stabilize codebook assignments and minimize reconstruction distortion:

Loss = Loss_recon(x, x_recon) + || sg[z_e(x)] - z_q(x) ||^2 + beta * || z_e(x) - sg[z_q(x)] ||^2

1. Reconstruction Loss: Optimizes both encoder and decoder paths to minimize pixel variance (implemented using standard Mean Squared Error).
2. Codebook Loss: Employs Vector Quantization dictionary optimization to move selected codebook entry vectors closer to natural encoder projections (uses a stop-gradient operator 'sg').
3. Commitment Loss: (scaled by hyperparameter beta = 0.25) Prevents the continuous encoder outputs from fluctuating wildly between divergent codebook entries.

### 3. Structural Comparison: Model Profiles

* Profile: Grayscale Minimal VQ-VAE (Fashion)
  - Input Shape: 1 x 28 x 28
  - Encoder Pipeline: nn.Sequential CNN Downsamplers
  - Residual Capacity: None (Minimal)
  - Codebook Size (K): 64 vocabulary words
  - Latent Bottleneck (D): 16 dimensions
  - Latent Token Output Map: 7 x 7 grid (49 integers total)
  - Data Compression Rate: ~16.0x bit reduction

* Profile: Upgraded RGB VQ-VAE (CIFAR-10)
  - Input Shape: 3 x 32 x 32
  - Encoder Pipeline: 3 Strided Convolutional layers + Residual Blocks
  - Residual Capacity: 2 Pre-activation Conv Stacks (32 hidden dims)
  - Codebook Size (K): 256 vocabulary words
  - Latent Bottleneck (D): 64 dimensions
  - Latent Token Output Map: 8 x 8 grid (64 integers total)
  - Data Compression Rate: ~48.0x bit reduction

---

## Local Setup & Execution Guide

### 1. Environment Isolation (Resolving PEP 668)
To prevent interfering with system-managed dependencies on modern OS environments, instantiate an isolated Python virtual environment inside your cloned directory:

# Generate the virtual environment footprint
python3 -m venv .venv

# Activate the isolated scope
source .venv/bin/activate

### 2. Package Installation
Install the project dependencies inside your active virtual environment context:

pip install -r requirements.txt

Core requirements: streamlit, torch, torchvision, numpy, matplotlib, pillow.

### 3. Launching the Web Workspace
Boot the application instance locally via the command line interface:

streamlit run app.py

The workspace wrapper will automatically orchestrate and map its processes onto your local network stack, typically projecting onto http://localhost:8501.

---

## Codebook Quality & Metrics Tracking
During training executions, model saturation is monitored using Codebook Perplexity. A low perplexity signifies "codebook collapse" (where the model only utilizes a small fraction of its vocabulary entries). This project's CIFAR training pipeline maintains high codebook perplexity markers, proving robust dictionary utilization over multiple training epochs.