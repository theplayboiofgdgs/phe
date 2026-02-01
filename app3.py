import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import torch.nn.functional as F
import altair as alt
import pandas as pd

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
st.write("Upload one or more chest X-rays and review AI predictions.")

uploaded_files = st.file_uploader(
    "Choose X-ray images",
    type=['jpg', 'jpeg', 'png'],
    accept_multiple_files=True
)

if uploaded_files:
    for uploaded_file in uploaded_files:
        st.divider()
        img = Image.open(uploaded_file).convert("RGB")
        st.image(img, caption=f"Uploaded X-ray: {uploaded_file.name}", use_column_width=True)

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

        # ------------------------------
        # DATA FOR CHART
        # ------------------------------
        df = pd.DataFrame({
            "Condition": ["NORMAL", "PNEUMONIA"],
            "Probability": [normal_prob, pneumonia_prob]
        })

        chart = alt.Chart(df).mark_bar().encode(
            x=alt.X("Condition", sort=None),
            y=alt.Y("Probability", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "Condition",
                scale=alt.Scale(
                    domain=["NORMAL", "PNEUMONIA"],
                    range=["#2ecc71", "#ff1a1a"]  # green & bright red
                ),
                legend=None
            )
        ).properties(height=300)

        st.subheader("Prediction Probabilities")
        st.altair_chart(chart, use_container_width=True)

        # ------------------------------
        # FINAL DECISION
        # ------------------------------
        final_label = "PNEUMONIA" if pneumonia_prob > normal_prob else "NORMAL"
        confidence = max(normal_prob, pneumonia_prob) * 100

        if final_label == "PNEUMONIA":
            st.error(f"🚨 Final Prediction: {final_label} ({confidence:.2f}% confidence)")
        else:
            st.success(f"✅ Final Prediction: {final_label} ({confidence:.2f}% confidence)")
