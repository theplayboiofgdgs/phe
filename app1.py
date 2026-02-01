import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import torch.nn.functional as F

# ------------------------------
# CONFIG
# ------------------------------
MODEL_PATH = "pneumonia_model.pth"
device = torch.device('cpu')

# ------------------------------
# LOAD MODEL
# ------------------------------
model = models.mobilenet_v2(weights=None)
try:
    model.classifier[1] = nn.Linear(model.last_channel, 2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    output_type = "two_class"
except RuntimeError:
    model.classifier[1] = nn.Linear(model.last_channel, 1)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    output_type = "binary"

model.eval()

# ------------------------------
# TRANSFORMS
# ------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ------------------------------
# STREAMLIT UI
# ------------------------------
st.title("🩺 Pneumonia Detection Dashboard")
st.write("Upload a chest X-ray and see the AI prediction.")

uploaded_file = st.file_uploader("Choose an X-ray image", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded X-ray", use_column_width=True)
    
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_tensor)
    
    if output_type == "two_class":
        probs = F.softmax(output, dim=1)[0]
        normal_prob = probs[0].item()
        pneumonia_prob = probs[1].item()
    else:
        prob = torch.sigmoid(output).item()
        pneumonia_prob = prob
        normal_prob = 1 - prob
    
    # Display probabilities
    st.subheader("Prediction Probabilities")
    st.bar_chart({"NORMAL": [normal_prob], "PNEUMONIA": [pneumonia_prob]})
    
    # Display final prediction
    final_label = "PNEUMONIA" if pneumonia_prob > normal_prob else "NORMAL"
    st.success(f" Final Prediction: {final_label} ({max(normal_prob, pneumonia_prob)*100:.2f}% confidence)")
