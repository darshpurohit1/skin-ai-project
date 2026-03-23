import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np
from remedies import skin_remedies
from fpdf import FPDF

# 1. Page Configuration
st.set_page_config(page_title="Skin-AI Assistant", page_icon="🩺", layout="centered")

# Custom CSS for Professional Look
st.markdown("""
    <style>
    .main { background-color: #f0f2f6; }
    .stButton>button { width: 100%; border-radius: 10px; height: 3em; background-color: #007bff; color: white; }
    </style>
    """, unsafe_allow_html=True)

# 2. PDF Generation Function
def create_pdf(result, advice, confidence):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 20)
    pdf.cell(200, 10, txt="Skin Analysis Report", ln=True, align='C')
    pdf.ln(10)
    
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt=f"Detected Condition: {result.upper()}", ln=True)
    pdf.cell(200, 10, txt=f"AI Confidence: {confidence:.2f}%", ln=True)
    pdf.ln(10)
    
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(200, 10, txt="Recommended Routine:", ln=True)
    pdf.ln(5)
    
    # Cleaning Markdown for PDF
    clean_advice = advice.replace("#", "").replace("*", "").replace("🔴", "").replace("🟤", "").replace("🟢", "")
    pdf.set_font("Arial", size=12)
    pdf.multi_cell(0, 10, txt=clean_advice)
    
    return pdf.output(dest='S').encode('latin-1')

# 3. Sidebar and Title
st.sidebar.title("🩺 Skin-AI Clinic")
st.sidebar.info("This AI tool analyzes skin conditions like Acne and Marks to suggest scientific remedies.")
st.title("🩺 Professional Skin Analyzer")

# 4. Model Loading
@st.cache_resource
def load_my_model():
    return tf.keras.models.load_model('skin_model.h5')

model = load_my_model()

# 5. File Upload
uploaded_file = st.file_uploader("Upload your skin photo...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(image, caption="Original Image", use_container_width=True)
    
    with col2:
        st.write("🔍 **Analyzing Skin Patterns...**")
        # Image Processing
        size = (150, 150)
        processed_image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
        img_array = np.asarray(processed_image) / 255.0
        img_reshape = img_array[np.newaxis, ...]
        
        # AI Prediction
        prediction = model.predict(img_reshape)
        class_names = ['acne', 'healthy', 'marks']
        result = class_names[np.argmax(prediction)]
        confidence = np.max(prediction) * 100

        st.success(f"**Result:** {result.upper()}")
        st.write(f"**Confidence Score:** {confidence:.2f}%")

    st.divider()

    # 6. Display English Remedies
    st.subheader("💡 Expert Recommendations")
    advice = skin_remedies.get(result, "Maintain a basic skincare routine.")
    st.markdown(advice)

    # 7. PDF Download Button
    pdf_data = create_pdf(result, advice, confidence)
    st.download_button(
        label="📥 Download Detailed Analysis Report (PDF)",
        data=pdf_data,
        file_name=f"Skin_Report_{result}.pdf",
        mime="application/pdf"
    )
else:
    st.info("Awaiting image upload for analysis...")