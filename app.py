import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import torch.nn.functional as F
import os
import pandas as pd
import matplotlib.pyplot as plt
import shutil

# ------------------------------
# CONFIG
# ------------------------------
MODEL_PATH = "mobilenet_pneumonia_final.pth"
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
# TRANSFORMS
# ------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ------------------------------
# LOAD HISTORY
# ------------------------------
if os.path.exists(HISTORY_FILE):
    history_df = pd.read_csv(HISTORY_FILE)
else:
    history_df = pd.DataFrame(columns=["filename", "prediction", "confidence", "approved"])

# ------------------------------
# STREAMLIT UI
# ------------------------------
st.title("🩺 Pneumonia Detection AI Dashboard")
st.write("Upload chest X-ray images, confirm prediction, and store for future training.")

uploaded_files = st.file_uploader(
    "Choose X-ray images", type=["jpg", "jpeg", "png"], accept_multiple_files=True
)

for uploaded_file in uploaded_files:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption=uploaded_file.name, use_container_width=True)
    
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
    
    # -------------------
    # SHOW CONFIDENCE PERCENTAGES
    # -------------------
    st.markdown("**Prediction Percentages:**")
    st.write(f"- NORMAL: {normal_prob*100:.2f}%")
    st.write(f"- PNEUMONIA: {pneumonia_prob*100:.2f}%")
    
    # Highlight prediction
    final_label = "PNEUMONIA" if pneumonia_prob > normal_prob else "NORMAL"
    st.success(f"🩺 AI Prediction: {final_label} ({max(normal_prob, pneumonia_prob)*100:.2f}% confidence)")
    
    # -------------------
    # LINE GRAPH WITH PERCENTAGES
    # -------------------
    fig, ax = plt.subplots()
    classes = ["NORMAL", "PNEUMONIA"]
    probs_list = [normal_prob, pneumonia_prob]
    ax.plot(classes, probs_list, marker='o', color='blue', linewidth=2)
    for i, p in enumerate(probs_list):
        ax.text(i, p + 0.02, f"{p*100:.1f}%", ha='center', fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Confidence")
    ax.set_title("Confidence Line Graph")
    st.pyplot(fig)
    
    # -------------------
    # CHECKBOX FOR CONFIRMATION
    # -------------------
    confirm_normal = st.checkbox(f"Confirm NORMAL for {uploaded_file.name}", key=uploaded_file.name+"_normal")
    confirm_phenomia = st.checkbox(f"Confirm PNEUMONIA for {uploaded_file.name}", key=uploaded_file.name+"_phenomia")
    
    # -------------------
    # MOVE IMAGE BASED ON CONFIRMATION
    # -------------------
    if confirm_normal:
        save_path = os.path.join(NORMAL_DIR, uploaded_file.name)
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"Saved to NORMAL folder")
        approved_label = "NORMAL"
    elif confirm_phenomia:
        save_path = os.path.join(PHENO_DIR, uploaded_file.name)
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"Saved to PHENOMIA folder")
        approved_label = "PNEUMONIA"
    else:
        approved_label = None
    
    # -------------------
    # SAVE HISTORY
    # -------------------
    history_df = pd.concat([history_df, pd.DataFrame([{
        "filename": uploaded_file.name,
        "prediction": final_label,
        "confidence": max(normal_prob, pneumonia_prob),
        "approved": approved_label
    }])], ignore_index=True)

# ------------------------------
# SAVE HISTORY CSV
# ------------------------------
history_df.to_csv(HISTORY_FILE, index=False)

# ------------------------------
# SHOW SESSION HISTORY
# ------------------------------
st.subheader("📝 History of Uploaded Images")
st.dataframe(history_df)
