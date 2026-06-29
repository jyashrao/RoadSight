import os
import json
import streamlit as st
from PIL import Image
import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import numpy as np
import matplotlib.pyplot as plt

# Set page config FIRST, before importing local modules
st.set_page_config(
    page_title="RoadSight - Unified Pavement Classification & Segmentation",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom imports
from src.models_arch import PavementNetMT
from src.utils import get_activation_maps

# Define file paths
MODELS_DIR = "models"
METRICS_PATH = os.path.join(MODELS_DIR, "metrics_summary.json")
CATEGORIES_PATH = os.path.join(MODELS_DIR, "categories.json")

# Premium CSS for Custom Styling (Dark Glassmorphic UI)
st.markdown("""
<style>
    /* Main Background & Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"], .stApp {
        font-family: 'Outfit', sans-serif;
        background-color: #0d1117;
        color: #c9d1d9;
    }
    
    /* Header styling */
    .main-title {
        background: linear-gradient(135deg, #58a6ff 0%, #bc8cff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 3rem;
        margin-bottom: 0.2rem;
        text-align: center;
    }
    
    .subtitle {
        color: #8b949e;
        font-size: 1.2rem;
        margin-bottom: 2rem;
        text-align: center;
    }
    
    /* Glassmorphism Card Wrapper */
    .glass-card {
        background: rgba(22, 27, 34, 0.6);
        border: 1px solid rgba(48, 54, 65, 0.8);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
    }
    
    .card-title {
        color: #58a6ff;
        font-size: 1.4rem;
        font-weight: 600;
        margin-bottom: 15px;
        border-bottom: 1px solid rgba(48, 54, 65, 0.5);
        padding-bottom: 8px;
    }
    
    /* Metrics numbers styling */
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #56d364;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
</style>
""", unsafe_allow_html=True)

# Helper to load category labels
def load_categories():
    if os.path.exists(CATEGORIES_PATH):
        with open(CATEGORIES_PATH, 'r') as f:
            return json.load(f)
    return ["asphalt", "cobblestone", "compacted", "concrete", "concrete plates", 
            "grass", "gravel", "ground", "paving stones", "sett"]

CATEGORIES = load_categories()

# Helper to load trained multi-task model
@st.cache_resource
def load_model(num_classes):
    onnx_path = os.path.join(MODELS_DIR, "pavementnet_mt.onnx")
    pth_path = os.path.join(MODELS_DIR, "pavementnet_mt.pth")
    
    # 1. Try to load ONNX model via onnxruntime
    try:
        import onnxruntime as ort
        if os.path.exists(onnx_path):
            session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
            return session, True, True
    except Exception as e:
        st.warning(f"Could not load ONNX model via onnxruntime: {e}. Falling back to PyTorch.")

    # 2. Try to load PyTorch pth weights
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PavementNetMT(num_classes=num_classes)
    if os.path.exists(pth_path):
        try:
            model.load_state_dict(torch.load(pth_path, map_location=device, weights_only=True))
            model.to(device)
            model.eval()
            return model, False, True
        except Exception as e:
            st.error(f"Error loading PyTorch model: {e}")
            
    return model, False, False

# Helper for image prediction and segmentation
def predict_and_segment(image, model_or_session, is_onnx, categories):
    width, height = image.size
    
    # Preprocessing
    img_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    img_tensor = img_transform(image).unsqueeze(0)
    
    if is_onnx:
        # ONNX Runtime Inference (CPU Optimized)
        img_np = img_tensor.numpy()
        ort_inputs = {model_or_session.get_inputs()[0].name: img_np}
        class_logits, seg_logits = model_or_session.run(None, ort_inputs)
        
        # Softmax in numpy for classification
        exp_logits = np.exp(class_logits[0] - np.max(class_logits[0]))
        probs = exp_logits / np.sum(exp_logits)
        top_indices = np.argsort(probs)[::-1]
        
        predictions = []
        for idx in top_indices:
            predictions.append({
                'class': categories[idx],
                'confidence': float(probs[idx])
            })
            
        # Sigmoid in numpy for segmentation
        seg_probs = 1.0 / (1.0 + np.exp(-seg_logits[0, 0]))
        mask_pil = Image.fromarray((seg_probs * 255).astype(np.uint8))
        mask_pil = mask_pil.resize((width, height), Image.Resampling.BILINEAR)
        mask_resized = np.array(mask_pil) / 255.0
        
        return predictions, mask_resized, img_tensor
        
    else:
        # PyTorch Inference (Fallback)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model_or_session.to(device)
        img_tensor = img_tensor.to(device)
        
        with torch.no_grad():
            class_logits, seg_logits = model(img_tensor)
            
            # Classification
            probabilities = torch.softmax(class_logits, dim=1)[0]
            probs = probabilities.cpu().numpy()
            top_indices = np.argsort(probs)[::-1]
            
            predictions = []
            for idx in top_indices:
                predictions.append({
                    'class': categories[idx],
                    'confidence': float(probs[idx])
                })
                
            # Segmentation
            seg_probs = torch.sigmoid(seg_logits)[0, 0].cpu().numpy()
            mask_pil = Image.fromarray((seg_probs * 255).astype(np.uint8))
            mask_pil = mask_pil.resize((width, height), Image.Resampling.BILINEAR)
            mask_resized = np.array(mask_pil) / 255.0
            
        return predictions, mask_resized, img_tensor

# Main Application Layout
st.markdown("<h1 class='main-title'>RoadSight</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Unified Road Pavement Classification & Segmentation System using a Custom Multi-Task SE-ResNet</p>", unsafe_allow_html=True)

# Sidebar navigation
st.sidebar.markdown("<h2 style='text-align: center; color: #58a6ff;'>Navigation</h2>", unsafe_allow_html=True)
app_mode = st.sidebar.radio("Go To:", ["🔍 Pavement Analysis Panel", "📊 Model Performance", "📝 Project Info"])

# Check if model training output exists
model_trained = os.path.exists(METRICS_PATH)

if app_mode == "🔍 Pavement Analysis Panel":
    st.markdown("<div class='glass-card'><div class='card-title'>Custom Multi-Task Network Status</div>", unsafe_allow_html=True)
    
    model_or_session, is_onnx, is_loaded = load_model(len(CATEGORIES))
    
    if not is_loaded:
        st.warning("⚠️ Weights for **PavementNetMT** were not found. Running in DEMO mode with simulated predictions and perspective segmentation.")
    else:
        backend_name = "ONNX Runtime (CPU Optimized)" if is_onnx else "PyTorch (GPU/CPU)"
        st.success(f"✔️ Loaded custom **PavementNetMT** weights successfully via {backend_name}! Classification + Segmentation active.")
        
    st.markdown("</div>", unsafe_allow_html=True)
    
    col_left, col_right = st.columns([1, 1])
    
    with col_left:
        st.markdown("<div class='glass-card'><div class='card-title'>Upload Pavement Image</div>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Upload an image of a road surface...", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption="Uploaded Image", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_right:
        st.markdown("<div class='glass-card'><div class='card-title'>Analysis & Predictions</div>", unsafe_allow_html=True)
        
        if uploaded_file is not None:
            with st.spinner("Analyzing image features..."):
                if is_loaded:
                    # Actual inference
                    preds, mask_resized, img_tensor = predict_and_segment(image, model_or_session, is_onnx, CATEGORIES)
                else:
                    # Simulated inference (demo fallback)
                    import random
                    preds = []
                    # Pick 3 random classes
                    random_classes = random.sample(CATEGORIES, 3)
                    weights = [0.72, 0.18, 0.10]
                    for r_class, weight in zip(random_classes, weights):
                        preds.append({'class': r_class, 'confidence': weight})
                    
                    # Generate a realistic road perspective trapezoid mask for segmentation simulation
                    w, h = image.size
                    mask_resized = np.zeros((h, w), dtype=np.float32)
                    for y in range(h // 2, h):
                        factor = (y - h//2) / (h//2)
                        left = int(w * (0.35 - 0.25 * factor))
                        right = int(w * (0.65 + 0.25 * factor))
                        mask_resized[y, left:right] = 1.0
                    
                    # Dummy tensor for activations
                    img_tensor = transforms.Compose([
                        transforms.Resize((128, 128)),
                        transforms.ToTensor()
                    ])(image).unsqueeze(0)
                
                # Show top prediction
                top_pred = preds[0]
                st.markdown(f"### Material: <span style='color:#bc8cff;'>{top_pred['class'].upper()}</span>", unsafe_allow_html=True)
                st.markdown(f"**Classification Confidence:** `{top_pred['confidence']*100:.2f}%`")
                st.progress(top_pred['confidence'])
                
                st.markdown("<br>**Probability Distribution (Top 3):**", unsafe_allow_html=True)
                for pred in preds[:3]:
                    st.write(f"- **{pred['class']}**: `{pred['confidence']*100:.2f}%`")
                    st.progress(pred['confidence'])
        else:
            st.info("Upload a road image on the left to see material classification and segmentations.")
            
        st.markdown("</div>", unsafe_allow_html=True)
        
    # Segmented Pavement Overlay Section
    if uploaded_file is not None:
        col_img1, col_img2 = st.columns([1, 1])
        with col_img1:
            st.markdown("<div class='glass-card'><div class='card-title'>Detected Pavement Area (Binary Mask)</div>", unsafe_allow_html=True)
            # Display raw mask
            st.image(mask_resized, caption="Pavement Mask Output", clamp=True, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col_img2:
            st.markdown("<div class='glass-card'><div class='card-title'>Marked Pavement Overlay</div>", unsafe_allow_html=True)
            # Create semi-transparent overlay
            width, height = image.size
            img_np = np.array(image).astype(np.float32) / 255.0
            mask_expanded = np.expand_dims(mask_resized, axis=-1)
            alpha = 0.45
            green_color = np.array([0.0, 0.8, 0.2]) # Nice vibrant green overlay for paved area
            overlay = (1.0 - alpha * mask_expanded) * img_np + (alpha * mask_expanded) * green_color
            overlay = np.clip(overlay, 0.0, 1.0)
            
            # Convert back to PIL Image to draw text banner
            overlay_uint8 = (overlay * 255).astype(np.uint8)
            overlay_pil = Image.fromarray(overlay_uint8)
            
            # Draw banner on the image using PIL
            from PIL import ImageDraw, ImageFont
            draw = ImageDraw.Draw(overlay_pil)
            
            # Calculate font size relative to image dimensions
            font_size = max(14, int(min(width, height) * 0.045))
            try:
                # Try to load standard fonts
                font = ImageFont.truetype("arial.ttf", font_size)
            except IOError:
                try:
                    font = ImageFont.truetype("DejaVuSans.ttf", font_size)
                except IOError:
                    font = ImageFont.load_default()
                    
            label_text = f"{top_pred['class'].upper()} ({top_pred['confidence']*100:.1f}%)"
            
            # Get text box size
            if hasattr(draw, 'textbbox'):
                text_w = draw.textbbox((0, 0), label_text, font=font)[2]
                text_h = draw.textbbox((0, 0), label_text, font=font)[3]
            else:
                text_w, text_h = draw.textsize(label_text, font=font)
                
            padding = 8
            rect_coords = [10, 10, 10 + text_w + 2 * padding, 10 + text_h + 2 * padding]
            
            # Dark transparent background with a blue border matching Outfit design style
            draw.rectangle(rect_coords, fill=(22, 27, 34, 220), outline=(88, 166, 255, 255), width=2)
            # Draw text inside (light purple color matching #bc8cff)
            draw.text((10 + padding, 10 + padding), label_text, fill=(188, 140, 255), font=font)
            
            st.image(overlay_pil, caption="Segmented Pavement Overlay & Material Highlight", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # Feature Map Activation Visualization
        st.markdown("<div class='glass-card'><div class='card-title'>Internal Feature Representation (First Conv Layer)</div>", unsafe_allow_html=True)
        st.markdown("""
        The shared encoder processes the image to extract edges, material grains, and textures. 
        Below are the **activation maps** from the first convolutional layer of the model's stem:
        """)
        
        if is_onnx:
            try:
                from src.models_arch import PavementNetMT
                py_model = PavementNetMT(num_classes=len(CATEGORIES))
                pth_path = os.path.join(MODELS_DIR, "pavementnet_mt.pth")
                if os.path.exists(pth_path):
                    py_model.load_state_dict(torch.load(pth_path, map_location="cpu", weights_only=True))
                act_maps = get_activation_maps(py_model, img_tensor.cpu())
            except Exception:
                act_maps = None
        else:
            act_maps = get_activation_maps(model_or_session, img_tensor)
        
        if act_maps is not None:
            num_filters = min(16, act_maps.shape[0])
            fig, axes = plt.subplots(4, 4, figsize=(10, 10))
            fig.patch.set_facecolor('#0d1117')
            
            for i in range(16):
                ax = axes[i // 4, i % 4]
                if i < num_filters:
                    f_map = act_maps[i]
                    f_map = (f_map - f_map.min()) / (f_map.max() - f_map.min() + 1e-8)
                    ax.imshow(f_map, cmap='magma')
                ax.axis('off')
                
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.info("Feature maps visualization not supported in demo mode.")
            
        st.markdown("</div>", unsafe_allow_html=True)

elif app_mode == "📊 Model Performance":
    st.markdown("<div class='glass-card'><div class='card-title'>PavementNetMT Metrics Summary</div>", unsafe_allow_html=True)
    
    if model_trained:
        with open(METRICS_PATH, 'r') as f:
            metrics = json.load(f)
            
        model_name = "PavementNetMT"
        m_data = metrics[model_name]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""
            <div style='background: rgba(30, 41, 59, 0.4); padding: 20px; border-radius: 12px; border: 1px solid rgba(71, 85, 105, 0.4); text-align: center;'>
                <div class='metric-label'>Test Classification Accuracy</div>
                <div class='metric-value'>{m_data['test_accuracy']:.2f}%</div>
                <div style='font-size: 0.85rem; color: #8b949e; margin-top: 5px;'>Parameters: {m_data['parameters_count']:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div style='background: rgba(30, 41, 59, 0.4); padding: 20px; border-radius: 12px; border: 1px solid rgba(71, 85, 105, 0.4); text-align: center;'>
                <div class='metric-label'>Test Segmentation mIoU</div>
                <div class='metric-value'>{m_data['test_iou']:.4f}</div>
                <div style='font-size: 0.85rem; color: #8b949e; margin-top: 5px;'>Scale: 0 (No overlap) to 1 (Perfect match)</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div style='background: rgba(30, 41, 59, 0.4); padding: 20px; border-radius: 12px; border: 1px solid rgba(71, 85, 105, 0.4); text-align: center;'>
                <div class='metric-label'>Model Backbone Type</div>
                <div class='metric-value' style='color:#bc8cff;'>SE-ResNet</div>
                <div style='font-size: 0.85rem; color: #8b949e; margin-top: 5px;'>Custom Multi-Task Architecture</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("</div>", unsafe_allow_html=True)
        
        col_c1, col_c2 = st.columns([3, 2])
        
        with col_c1:
            st.markdown("<div class='glass-card'><div class='card-title'>Multi-Task Training History Curves</div>", unsafe_allow_html=True)
            curves_path = os.path.join(MODELS_DIR, "pavementnet_mt_training_curves.png")
            if os.path.exists(curves_path):
                st.image(curves_path, use_container_width=True)
            else:
                st.info("Training curves plot not found.")
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col_c2:
            st.markdown("<div class='glass-card'><div class='card-title'>Classification Confusion Matrix</div>", unsafe_allow_html=True)
            conf_path = os.path.join(MODELS_DIR, "pavementnet_mt_conf_matrix.png")
            if os.path.exists(conf_path):
                st.image(conf_path, use_container_width=True)
            else:
                st.info("Confusion matrix plot not found.")
            st.markdown("</div>", unsafe_allow_html=True)
            
        st.markdown("<div class='glass-card'><div class='card-title'>Detailed Classification Report</div>", unsafe_allow_html=True)
        st.text(m_data['report_str'])
        st.markdown("</div>", unsafe_allow_html=True)
        
    else:
        st.warning("⚠️ No trained models detected. Please run the training script first!")
        st.markdown("""
        To train **PavementNetMT** on your dataset (using pseudo-masks generated), run the following command:
        ```bash
        python src/train.py
        ```
        """)
        st.markdown("</div>", unsafe_allow_html=True)

elif app_mode == "📝 Project Info":
    st.markdown("<div class='glass-card'><div class='card-title'>Custom Multi-Task Learning System</div>", unsafe_allow_html=True)
    st.markdown("""
    ### Topic: Joint Pavement Material Classification and Road Segmentation
    
    #### 1. Architecture Design: PavementNetMT
    Unlike standard networks that operate on a single task, **PavementNetMT** features a **Multi-Task Architecture** designed from scratch:
    *   **Shared Encoder Backbone**: Employs a series of **Squeeze-and-Excitation (SE) Residual Blocks**. These blocks dynamically recalibrate channel-wise feature maps, focusing the network's attention on the specific patterns and textures of pavement materials (like the roughness of gravel, layout of paving stones, or cracks in concrete).
    *   **Classification Head**: A branch connected to the bottleneck layer that averages the final feature maps and classifies them into one of the 10 pavement material types.
    *   **Segmentation Decoder**: A U-Net-like upsampling decoder that recovers spatial resolution through skip connections from the encoder layers, producing a high-resolution binary mask indicating which pixels represent the road surface.
    
    #### 2. The Dataset & Pseudo-Label Generation
    *   The models are evaluated against the **Deep Pavements Dataset** consisting of 5,000 images divided equally among 10 categories (Asphalt, Cobblestone, Compacted, Concrete, Concrete Plates, Grass, Gravel, Ground, Paving Stones, Sett).
    *   Since the dataset only has image-level category labels, we generated **dense segmentation masks (road vs background)** by passing the dataset through a pre-trained Cityscapes SegFormer model. These generated pseudo-masks were then used to train the custom `PavementNetMT` model end-to-end.
    
    #### 3. Joint Optimization
    The model is optimized using a joint loss function:
    $$\\text{Loss}_{\\text{total}} = \\text{Loss}_{\\text{classification}} (\\text{CrossEntropy}) + \\text{Loss}_{\\text{segmentation}} (\\text{BCE} + \\text{Dice})$$
    This encourages the shared encoder to extract features that are simultaneously representative of the material texture (for classification) and the road geometry (for segmentation).
    """)
    st.markdown("</div>", unsafe_allow_html=True)
