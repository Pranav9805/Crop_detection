import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# ========================
# Page Config
# ========================
st.set_page_config(page_title="Crop Disease Detector", page_icon="🌿", layout="wide")

st.markdown("""
<style>

.main{
    background-color:#0f172a;
}

.hero{
    background:linear-gradient(135deg,#10b981,#059669);
    padding:30px;
    border-radius:20px;
    text-align:center;
    color:white;
    margin-bottom:20px;
}

.result-card{
    background:#1e293b;
    padding:20px;
    border-radius:20px;
    color:white;
    margin-top:20px;
}

</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>🌱 Smart Crop Disease Detector</h1>
<p>AI Powered Plant Health Analysis</p>
</div>
""", unsafe_allow_html=True)



# ========================
# Model Architecture (Exact match to training)
# ========================
class CropDiseaseCNN(nn.Module):
    def __init__(self, num_classes):
        super(CropDiseaseCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128 * 16 * 16, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# ========================
# Load Model
# ========================
@st.cache_resource
def load_model_and_classes():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st.sidebar.write(f"**Device:** {device}")

    model_path = "crop_disease_model.pth"

    try:
        state_dict = torch.load(model_path, map_location=device)
    except Exception as e:
        st.error(f"Error loading model file: {e}")
        return None, None, None

    # Detect number of classes
    if 'classifier.3.weight' in state_dict:
        num_classes = state_dict['classifier.3.weight'].shape[0]
    else:
        st.error("Unexpected model structure.")
        return None, None, None

    st.sidebar.success(f"Detected **{num_classes}** classes (your model has {num_classes})")

    # === REPLACE THIS LIST WITH YOUR EXACT 29 CLASS NAMES IN ORDER ===
    class_names = [
        'Apple - Apple Scab',
        'Apple - Black Rot',
        'Apple - Cedar Apple Rust',
        'Apple - Healthy',
        'Bell Pepper - Bacterial Spot',
        'Bell Pepper - Healthy',
        'Cherry - Healthy',
        'Cherry - Powdery Mildew',
        'Corn - Cercospora Leaf Spot',
        'Corn - Common Rust',
        'Corn - Healthy',
        'Corn - Northern Leaf Blight',
        'Grape - Black Rot',
        'Grape - Esca',
        'Grape - Healthy',
        'Grape - Leaf Blight',
        'Peach - Bacterial Spot',
        'Peach - Healthy',
        'Potato - Early Blight',
        'Potato - Healthy',
        'Potato - Late Blight',
        'Strawberry - Healthy',
        'Strawberry - Leaf Scorch',
        'Tomato - Bacterial Spot',
        'Tomato - Early Blight',
        'Tomato - Healthy',
        'Tomato - Late Blight',
        'Tomato - Septoria Leaf Spot',
        'Tomato - Yellow Leaf Curl Virus'
   ]
    # ==============================================================

    if len(class_names) != num_classes:
        st.error(f"Mismatch! List has {len(class_names)} names, but model needs **{num_classes}**.")
        st.info("Run your training script with print(full_dataset.classes) and copy here.")
        return None, None, None

    model = CropDiseaseCNN(num_classes=num_classes)
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)

    st.success("✅ Model loaded successfully!")
    return model, class_names, device

model, class_names, device = load_model_and_classes()

# ========================
# Transform
# ========================
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

recommendations = {

    "Potato - Early Blight":
    "Remove infected leaves and apply fungicide.",

    "Potato - Late Blight":
    "Avoid overhead watering and use copper fungicide.",

    "Tomato - Early Blight":
    "Use disease resistant varieties and fungicide.",

    "Tomato - Late Blight":
    "Remove infected plants immediately.",

    "Apple - Apple Scab":
    "Prune affected branches and spray fungicide."

}

# ========================
# UI
# ========================
if model is not None:
    uploaded_file = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

        with st.spinner("Predicting..."):
            input_tensor = transform(image).unsqueeze(0).to(device)
            with torch.no_grad():
                output = model(input_tensor)
                probs = torch.nn.functional.softmax(output[0], dim=0)
                confidence, idx = torch.max(probs, 0)

            pred = class_names[idx.item()]
            conf = confidence.item() * 100

        st.markdown("""
        <div class="result-card">
        <h2>Prediction Result</h2>
        </div>
        """, unsafe_allow_html=True)

        st.success(pred)

        st.write(f"Confidence : {conf:.2f}%")

        st.progress(conf/100)
    

        if "healthy" in pred.lower():
            st.success("✅ Plant is Healthy")
            st.balloons()
        else:
            st.error("⚠ Disease Detected")
            if pred in recommendations:
                st.info(recommendations[pred])

        st.write("### Top 5")
        top5_prob, top5_idx = torch.topk(probs, 5)
        for i in range(5):
            st.write(f"{i+1}. **{class_names[top5_idx[i]]}** - {top5_prob[i].item()*100:.2f}%")
else:
    st.error("Model not loaded — fix the class_names list above.")

st.caption("Crop Disease Detector • PyTorch + Streamlit")