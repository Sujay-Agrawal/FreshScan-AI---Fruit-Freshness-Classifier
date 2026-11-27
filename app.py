import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import textwrap

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="FreshScan AI",
    page_icon="🍃",
    layout="wide"
)

# =========================================================
# LOAD MODEL
# =========================================================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("fruit_classificatio-model.keras")

model = load_model()

# Change this order to match your training class indices
CLASS_NAMES = ["Fresh", "Rotten"]


# =========================================================
# CSS
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #F5F7F2;
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1400px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

#MainMenu, footer, header {
    visibility: hidden;
}

/* HERO - REDUCED SIZE */
.hero {
    background: linear-gradient(120deg, #143D2B, #245B3F);
    padding: 24px 32px;
    border-radius: 20px;
    margin-bottom: 24px;
}

.hero-label {
    color: #B9E769;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
}

.hero-title {
    color: #FFFFFF;
    font-family: 'Manrope', sans-serif;
    font-size: 32px;
    font-weight: 800;
    line-height: 1.15;
    margin: 8px 0;
}

.hero-description {
    color: #D3E5D8;
    font-size: 15px;
    margin-bottom: 12px;
}

.hero-pill {
    display: inline-block;
    background: rgba(255,255,255,0.10);
    color: #E5F4E6;
    padding: 6px 12px;
    border-radius: 30px;
    font-size: 12px;
}

/* HEADINGS */
.section-title {
    color: #173D2A;
    font-size: 23px;
    font-weight: 800;
}

.section-subtitle {
    color: #7A887E;
    font-size: 14px;
    margin-bottom: 16px;
}

/* Fix for the Class Probabilities text fading out */
h4, .stMarkdown h4, .stMarkdown p {
    color: #173D2A !important;
}

/* FULL WIDTH UPLOADER */
[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1.5px dashed #C5D6C7;
    border-radius: 18px;
    padding: 10px 20px;
    transition: 0.2s ease;
}

[data-testid="stFileUploader"]:hover {
    border-color: #6E9878;
    background: #FBFDFB;
}

[data-testid="stFileUploader"] button {
    background: #1B4931 !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 10px 22px !important;
    font-weight: 700 !important;
    white-space: nowrap !important;
}

[data-testid="stFileUploader"] button:hover {
    background: #2C6945 !important;
    color: white !important;
}

[data-testid="stFileUploader"] small {
    color: #778579 !important;
}

/* CARDS */
.panel {
    background: #FFFFFF;
    border: 1px solid #E5EBE3;
    border-radius: 20px;
    padding: 24px;
}

.metric-label {
    color: #758278;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #173D2A;
    font-family: 'Manrope', sans-serif;
    font-size: 34px;
    font-weight: 800;
}

/* BUTTON */
.stButton > button {
    background: #1B4931;
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px;
    font-weight: 700;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #2C6945;
    color: white;
    border: none;
}

/* IMAGE */
[data-testid="stImage"] img {
    border-radius: 16px;
}

/* FOOTER */
.footer-text {
    color: #849086;
    text-align: center;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# HERO
# =========================================================
hero_html = textwrap.dedent("""
<div class="hero">
    <div class="hero-label">AI-POWERED FOOD QUALITY INTELLIGENCE</div>
    <h1 class="hero-title">Is your produce fresh<br>or past its prime?</h1>
    <p class="hero-description">
        Upload a fruit or vegetable image and let our deep learning model
        analyze its condition in seconds.
    </p>
    <div class="hero-pill">
        ✦ Image classification &nbsp; · &nbsp; Instant AI analysis
    </div>
</div>
""").strip()

st.markdown(hero_html, unsafe_allow_html=True)


# =========================================================
# UPLOAD SECTION (FULL WIDTH)
# =========================================================
st.markdown(
    '<div class="section-title">Upload your image</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subtitle">Select a clear photo of fruit or vegetables to analyze.</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Browse files",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="collapsed"
)


# =========================================================
# PREVIEW + RESULTS
# =========================================================
preview_col, result_col = st.columns([1, 1], gap="large")

image = None


# =========================================================
# IMAGE PREVIEW
# =========================================================
with preview_col:

    st.markdown(
        '<div class="section-title">Image preview</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">Your selected image</div>',
        unsafe_allow_html=True
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(image, use_container_width=True)

        st.success("Image uploaded successfully")

        analyze = st.button(
            "✦  Analyze freshness",
            use_container_width=True
        )

    else:

        ready_card = textwrap.dedent("""
        <div style="background:white;border:1px solid #E5EBE3;
                    border-radius:20px;padding:35px;text-align:center;">
            <div style="font-size:45px;">🍎</div>
            <h3 style="color:#173D2A;">Ready to scan?</h3>
            <p style="color:#7A887E;">
                Upload an image above to get started with AI analysis.
            </p>
        </div>
        """).strip()

        st.markdown(ready_card, unsafe_allow_html=True)

        analyze = False


# =========================================================
# ANALYSIS RESULTS
# =========================================================
with result_col:

    st.markdown(
        '<div class="section-title">Analysis results</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">AI-generated freshness prediction</div>',
        unsafe_allow_html=True
    )

    if uploaded_file is not None and analyze:

        try:

            # ---------------- IMAGE PREPROCESSING ----------------
            input_shape = model.input_shape

            img_height = input_shape[1]
            img_width = input_shape[2]

            resized_image = image.resize((img_width, img_height))

            img_array = np.array(resized_image, dtype=np.float32)
            img_array = img_array / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            # ---------------- PREDICTION ----------------
            with st.spinner("Analyzing image..."):

                raw_prediction = model.predict(img_array, verbose=0)

            prediction = np.array(raw_prediction).flatten()

            # Binary sigmoid: one output
            if len(prediction) == 1:

                rotten_probability = float(prediction[0])

                probabilities = np.array([
                    1 - rotten_probability,
                    rotten_probability
                ])

            # Binary softmax: two outputs
            elif len(prediction) == 2:

                probabilities = prediction

            else:

                st.error("Unexpected model output shape.")
                st.stop()

            # ---------------- RESULT ----------------
            predicted_index = int(np.argmax(probabilities))
            predicted_class = CLASS_NAMES[predicted_index]
            confidence = float(probabilities[predicted_index]) * 100

            if predicted_class.lower() == "fresh":

                result_color = "#267343"
                result_bg = "#E8F4E8"
                icon = "🍃"
                message = "The model classifies this produce as fresh."

            else:

                result_color = "#B45336"
                result_bg = "#FFF0E8"
                icon = "⚠️"
                message = "The model classifies this produce as rotten."

            # ---------------- RESULT CARD ----------------
            result_html = textwrap.dedent(f"""
            <div style="background:{result_bg};border-radius:20px;
                        padding:28px;margin-top:4px;
                        border:1px solid rgba(0,0,0,0.04);">
                <div style="color:{result_color};font-size:12px;
                            font-weight:800;letter-spacing:1px;">
                    MODEL PREDICTION
                </div>
                <div style="color:{result_color};font-size:36px;
                            font-weight:800;margin-top:12px;">
                    {icon} {predicted_class}
                </div>
                <p style="color:{result_color};margin-bottom:0;">
                    {message}
                </p>
            </div>
            """).strip()

            st.markdown(result_html, unsafe_allow_html=True)

            # ---------------- CONFIDENCE ----------------
            confidence_html = textwrap.dedent(f"""
            <div class="panel">
                <div class="metric-label">Prediction confidence</div>
                <div class="metric-value">{confidence:.2f}%</div>
            </div>
            """).strip()

            st.markdown(confidence_html, unsafe_allow_html=True)

            # ---------------- CLASS PROBABILITIES ----------------
            st.markdown("#### Class probabilities")

            for i, class_name in enumerate(CLASS_NAMES):

                score = float(probabilities[i]) * 100

                st.markdown(f"**{class_name}** — {score:.2f}%")

        except Exception as e:

            st.error(f"Prediction error: {e}")

    else:

        awaiting_card = textwrap.dedent("""
        <div style="background:white;border:1px solid #E5EBE3;
                    border-radius:20px;padding:35px;">
            <div style="font-size:45px;">🔬</div>
            <h3 style="color:#183E2B;">Awaiting image</h3>
            <p style="color:#7B887E;">
                Your prediction, confidence score and class probabilities
                will appear here after analysis.
            </p>
        </div>
        """).strip()

        st.markdown(awaiting_card, unsafe_allow_html=True)


# =========================================================
# FOOTER
# =========================================================
st.divider()

st.markdown("""
<div class="footer-text">
    FreshScan AI · Powered by Deep Learning<br>
    AI predictions are estimates and are not a guarantee of food safety.
</div>
""", unsafe_allow_html=True)