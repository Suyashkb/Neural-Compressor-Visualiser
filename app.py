import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps # Adding PIL for clean custom transformations
from config import DATASET_CONFIGS
from src.pipeline import load_model_on_cpu, run_inference

# --- Page Layout Setup ---
st.set_page_config(page_title="Neural Compression Visualizer", page_icon="🧠", layout="wide")

st.title("🧠 Discrete Latent Space Visualizer (VQ-VAE)")
st.markdown("""
This dashboard showcases vector-quantized neural compression. A continuous image is passed 
through a convolutional encoder, snapped to the nearest vector in a learned discrete codebook, 
and reconstructed entirely from integers.
""")
st.write("---")

# --- Sidebar Controls ---
st.sidebar.header("🛠️ Model Configuration")
dataset_choice = st.sidebar.selectbox("Select Target Dataset & Architecture:", options=list(DATASET_CONFIGS.keys()))
cfg = DATASET_CONFIGS[dataset_choice]

@st.cache_resource
def get_model(dataset_name):
    from config import DATASET_CONFIGS
    cfg_target = DATASET_CONFIGS[dataset_name]
    return load_model_on_cpu(cfg_target)

with st.spinner("Loading PyTorch model checkpoints..."):
    model = get_model(dataset_choice)

# --- NEW: Dual Input Mode Selector ---
st.sidebar.subheader("🖼️ Image Selection Mode")
input_mode = st.sidebar.radio("Choose Input Source:", ["Use Preloaded Evaluation Dataset", "Upload Custom Image"])

selected_img = None

if input_mode == "Use Preloaded Evaluation Dataset":
    @st.cache_data
    def load_eval_data(path):
        data = np.load(path)
        return data["images"], data["labels"], data["class_names"]

    images, labels, class_names = load_eval_data(cfg["data_path"])
    sample_idx = st.sidebar.slider("Select an Evaluation Image index:", 0, len(images) - 1, 0)
    
    selected_img = images[sample_idx]
    # Ensure shape safety if preloaded dataset has channel first or squeezed states
    if not cfg["is_rgb"] and len(selected_img.shape) == 3:
        selected_img = selected_img.squeeze()
        
    st.sidebar.metric("True Label Class", f"{class_names[labels[sample_idx]]}")

else:
    uploaded_file = st.sidebar.file_uploader("Upload an Image (.png, .jpg, .jpeg)", type=["png", "jpg", "jpeg"])
    
    if uploaded_file is not None:
        # Open and preprocess custom asset safely
        raw_pil = Image.open(uploaded_file)
        
        # 1. Force convert to correct lighting scheme space
        if not cfg["is_rgb"]:
            raw_pil = ImageOps.grayscale(raw_pil)
            target_size = (28, 28)
        else:
            raw_pil = raw_pil.convert("RGB")
            target_size = (32, 32)
            
        # 2. Crop to square and resize cleanly using PIL high-quality resampling
        cropped_pil = ImageOps.fit(raw_pil, target_size, Image.Resampling.LANCZOS)
        
        # 3. Scale back down into a normalized float array matching data profiles [0, 1]
        selected_img = np.array(cropped_pil).astype(np.float32) / 255.0
    else:
        st.info("👋 Upload an image in the sidebar to test custom inference generalization!")
        st.stop()

# --- Quantitative Analytics Card ---
h, w = cfg["latent_dim"]
total_tokens = h * w
raw_bits = (32 * 32 * 3 * 8) if cfg["is_rgb"] else (28 * 28 * 1 * 8)
quantized_bits = total_tokens * 8 
compression_factor = raw_bits / quantized_bits

st.sidebar.write("---")
st.sidebar.subheader("📊 Quantization Analytics")
st.sidebar.metric("Discrete Latent Grid", f"{h} × {w} ({total_tokens} integers)")
st.sidebar.metric("Theoretical Compression Ratio", f"{compression_factor:.1f}x reduction")

# --- Execute Inference ---
latent_tokens, reconstructed_img = run_inference(model, selected_img, cfg)

# --- UI Columns Matrix Layout with CRISP Upscaling ---
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("1️⃣ Input Image")
    fig_orig, ax_orig = plt.subplots(figsize=(4, 4))
    
    # CRITICAL: Using 'nearest' interpolation turns raw pixels into crisp squares instead of blur!
    if not cfg["is_rgb"]:
        ax_orig.imshow(selected_img, cmap="gray", interpolation="nearest")
    else:
        display_orig = selected_img.transpose(1, 2, 0) if selected_img.shape[0] == 3 else selected_img
        ax_orig.imshow(display_orig, interpolation="nearest")
    ax_orig.axis("off")
    st.pyplot(fig_orig, use_container_width=True)

with col2:
    st.subheader(f"2️⃣ Latent Token Grid ({h}x{w})")
    fig_tok, ax_tok = plt.subplots(figsize=(4, 4))
    
    im_tok = ax_tok.imshow(latent_tokens, cmap="tab20", interpolation="nearest")
    ax_tok.axis("off")
    ax_tok.set_xticks(np.arange(-0.5, w, 1), minor=True)
    ax_tok.set_yticks(np.arange(-0.5, h, 1), minor=True)
    ax_tok.grid(which="minor", color="w", linestyle="-", linewidth=1.5)
    st.pyplot(fig_tok, use_container_width=True)
    st.caption("Each pixel above represents a discrete integer vector coordinate location index inside our codebook matrix library.")

with col3:
    st.subheader("3️⃣ VQ Reconstruction")
    fig_rec, ax_rec = plt.subplots(figsize=(4, 4))
    
    # CRITICAL: Match nearest-neighbor interpolation here to maintain visual comparative crispness
    if not cfg["is_rgb"]:
        ax_rec.imshow(reconstructed_img, cmap="gray", interpolation="nearest")
    else:
        ax_rec.imshow(reconstructed_img, interpolation="nearest")
    ax_rec.axis("off")
    st.pyplot(fig_rec, use_container_width=True)