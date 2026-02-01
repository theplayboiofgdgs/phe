import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import torch.nn.functional as F
import os
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------
# CONFIG
# ------------------------------
MODEL_PATH = "pneumonia_model.pth"
device = torch.device("cpu")

PHENO_DIR = "phenomia"
NORMAL_DIR = "normal"
HISTORY_FILE = "uploads_history.csv"

os.makedirs(PHENO_DIR, exist_ok=True)
os.makedirs(NORMAL_DIR, exist_ok=True)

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
# TRANSFORM
# ------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ------------------------------
# HISTORY LOAD
# ------------------------------
if os.path.exists(HISTORY_FILE):
    history_df = pd.read_csv(HISTORY_FILE)
else:
    history_df = pd.DataFrame(columns=["filename", "prediction", "confidence", "approved"])

# ------------------------------
# STREAMLIT UI
# ------------------------------
st.title("🩺 Pneumonia Detection AI Dashboard")
st.write("Upload chest X-ray images to predict, store, and track history.")

uploaded_files = st.file_uploader("Choose X-ray images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

for uploaded_file in uploaded_files:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption=uploaded_file.name, use_column_width=True)
    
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
    
    # Decide prediction
    final_label = "PNEUMONIA" if pneumonia_prob > normal_prob else "NORMAL"
    final_conf = max(normal_prob, pneumonia_prob)
    
    # -------------------
    # SAVE IMAGE TO FOLDER
    # -------------------
    save_folder = PHENO_DIR if final_label=="PNEUMONIA" else NORMAL_DIR
    save_path = os.path.join(save_folder, uploaded_file.name)
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    # -------------------
    # APPROVE BUTTON
    # -------------------
    approve = st.checkbox(f"Approve prediction for {uploaded_file.name}", key=uploaded_file.name)
    
    # Save history (secret approval)
    history_df = pd.concat([history_df, pd.DataFrame([{
        "filename": uploaded_file.name,
        "prediction": final_label,
        "confidence": final_conf,
        "approved": approve
    }])], ignore_index=True)
    
    # -------------------
    # LINE GRAPH OF CONFIDENCE
    # -------------------
    fig, ax = plt.subplots()
    ax.plot([0,1], [normal_prob, pneumonia_prob], marker='o')
    ax.set_xticks([0,1])
    ax.set_xticklabels(["NORMAL", "PNEUMONIA"])
    ax.set_ylim(0,1)
    ax.set_ylabel("Confidence")
    ax.set_title("Confidence Line Graph")
    st.pyplot(fig)

# ------------------------------
# SAVE HISTORY CSV
# ------------------------------
history_df.to_csv(HISTORY_FILE, index=False)

# ------------------------------
# SHOW SESSION HISTORY BELOW
# ------------------------------
st.subheader("📝 History of Uploaded Images")
st.dataframe(history_df)
