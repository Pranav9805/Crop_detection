import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

# --- 1. THE BLUEPRINT (Architecture) ---
# This must match your training code exactly!
class crop_disease_classification(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 32, kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Dropout(p=0.4),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(p=0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# --- 2. LOADING THE WEIGHTS ---
@st.cache_resource
def load_model():
    # Create the empty structure
    model = crop_disease_classification(in_channels=3, num_classes=29)
    
    # Load the weights into that structure
    # Use 'crop_disease_model.pth' (your state_dict file)
    state_dict = torch.load('my_model_weights.pth', map_location='cpu')
    model.load_state_dict(state_dict)
    
    model.eval()
    return model

model = load_model()

import os

# Point this to the same 'train' folder you used for training
data_dir = r'C:/Users/Prajwal/Documents/crop_disease_prediction/Plant Village Dataset/train'

# This gets all folder names and sorts them alphabetically
CLASS_NAMES = sorted([f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f))]) 


def predict(image):
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        output = model(tensor)
        prob = F.softmax(output, dim=1)
        conf, idx = torch.max(prob, 1)
    return idx.item(), conf.item()

# --- 5. STREAMLIT UI ---
st.title("Crop Disease Predictor")
uploaded_file = st.file_uploader("Upload Leaf Image", type=['jpg', 'png', 'jpeg'])

if uploaded_file:
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption="Uploaded Image", use_container_width=True)
    
    if st.button("Predict"):
        idx, confidence = predict(img)
        
        # Display index and name
        label = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else f"Unknown Index {idx}"
        
        st.write(f"### Result: {label}")
        st.write(f"**Confidence:** {confidence*100:.2f}%")