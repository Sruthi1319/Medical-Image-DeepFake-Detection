
import os
import io
import uuid
import hashlib
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.express as px

from PIL import Image, ImageOps

from modules import detector
from modules.gradcam import create_heatmap
from modules.localization import create_localization
from modules.integrity_score import calculate_integrity, risk_level
from modules.report_generator import generate_report


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Medical Image DeepFake Detection",
    page_icon="🩺",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
UPLOAD_DIR = os.path.join(OUTPUT_DIR, "uploads")
REPORT_DIR = os.path.join(OUTPUT_DIR, "reports")

for folder in [OUTPUT_DIR, UPLOAD_DIR, REPORT_DIR]:
    os.makedirs(folder, exist_ok=True)


# =====================================================
# 2. CSS
# =====================================================

def load_css():

    css_path = os.path.join(
        BASE_DIR,
        "assets",
        "styles.css"
    )

    if os.path.exists(css_path):

        with open(css_path, "r", encoding="utf-8") as file:

            st.markdown(
                f"<style>{file.read()}</style>",
                unsafe_allow_html=True
            )


load_css()


# =====================================================
# 3. MODEL LOADING
# =====================================================

@st.cache_resource
def load_hybrid_model():

    return detector.load_model()


try:

    model = load_hybrid_model()
    model_error = None

except Exception as error:

    model = None
    model_error = str(error)


# =====================================================
# 4. SESSION STATE
# =====================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "results" not in st.session_state:
    st.session_state.results = []


# =====================================================
# 5. IMAGE HASH
# =====================================================

def calculate_hash(image_bytes):

    return hashlib.sha256(image_bytes).hexdigest()


# =====================================================
# 6. SAVE UPLOADED IMAGE
# =====================================================

def save_uploaded_image(image, filename):

    unique_name = (
        f"{uuid.uuid4().hex}_"
        f"{os.path.basename(filename)}"
    )

    image_path = os.path.join(
        UPLOAD_DIR,
        unique_name
    )

    image.save(
        image_path,
        format="PNG"
    )

    return image_path


# =====================================================
# 7. IMAGE PREDICTION
# =====================================================

def predict_medical_image(image):

    if model is None:

        raise RuntimeError(
            "Hybrid model is not loaded."
        )

    prediction, confidence = detector.predict_image(image)

    confidence_percent = confidence * 100

    return prediction, confidence_percent


# =====================================================
# 8. GRAD-CAM GENERATION
# =====================================================

def generate_gradcam(image_path):

    try:

        heatmap_path = create_heatmap(image_path)

        if (
            heatmap_path
            and os.path.exists(heatmap_path)
        ):

            return heatmap_path, None

        return None, "Grad-CAM image was not generated."

    except Exception as error:

        return None, str(error)


# =====================================================
# 9. SUSPICIOUS REGION VISUALIZATION
# =====================================================

def generate_localization(image_path):

    try:

        localization_path = create_localization(
            image_path
        )

        if (
            localization_path
            and os.path.exists(localization_path)
        ):

            return localization_path, None

        return None, (
            "Suspicious-region visualization "
            "was not generated."
        )

    except Exception as error:

        return None, str(error)


# =====================================================
# 10. PDF REPORT
# =====================================================

def create_pdf_report(record):

    pdf_path = os.path.join(
        REPORT_DIR,
        f"{uuid.uuid4().hex}_medical_report.pdf"
    )

    generate_report(
        pdf_path,
        record["Prediction"],
        record["Confidence"],
        record["Integrity Score"],
        record["Risk Level"],
        image_path=record["Image Path"],
        heatmap_path=record.get("Heatmap Path")
    )

    with open(pdf_path, "rb") as file:

        pdf_bytes = file.read()

    return pdf_bytes


# =====================================================
# 11. HEADER
# =====================================================

st.markdown(
    """
    <div class="main-title">
        🛡️ AI Assisted Medical Image DeepFake Detection
    </div>

    <div class="sub-title">
        AI-Assisted Medical Image Integrity Verification System
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# 12. SIDEBAR
# =====================================================

st.sidebar.title("🏥 Medical AI System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Batch Image Analysis",
        "Analysis History",
        "Explainable AI",
        "Model Information",
        "About Project"
    ]
)

st.sidebar.divider()

if model is not None:

    st.sidebar.success(
        "🟢 Hybrid Model Online"
    )

    class_names = detector.class_names

    st.sidebar.metric(
        "Number of Classes",
        len(class_names)
    )

    st.sidebar.caption(
        "Architecture: ResNet-50 + DWT + Attention"
    )

else:

    st.sidebar.error(
        "🔴 Model Not Loaded"
    )

    if model_error:

        st.sidebar.caption(model_error)


# =====================================================
# 13. MODEL INFORMATION
# =====================================================

if page == "Model Information":

    st.header("🧠 Model Information")

    st.write(
        "**Model Architecture:** "
        "ResNet-50 + DWT + Attention"
    )

    st.write("""
    The system uses a hybrid deep learning architecture
    to classify medical images into Real and Fake classes.
    """)

    st.subheader("Main Components")

    st.markdown("""
    - **ResNet-50:** Extracts spatial features from medical images.
    - **Discrete Wavelet Transform (DWT):** Extracts frequency-related features.
    - **Attention Mechanism:** Helps the model focus on important feature regions.
    - **Feature Fusion:** Combines spatial and frequency features.
    - **Classification Layer:** Predicts the image category.
    """)

    if model is not None:

        st.success(
            "Hybrid model loaded successfully."
        )

        st.write("**Available Classes:**")

        st.write(detector.class_names)

    else:

        st.error(
            "Model could not be loaded."
        )

        if model_error:
            st.code(model_error)

    st.info(
        "The model checkpoint is loaded from "
        "weights/best_model.pth."
    )


# =====================================================
# 14. ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.header("📖 About Project")

    st.write("""
    AI-Assisted Medical Image Integrity Verification System
    is a research prototype designed to identify potentially
    manipulated medical images.

    The system supports X-ray, MRI and CT images when these
    image types are represented in the training dataset.
    """)

    st.subheader("Main Objectives")

    st.markdown("""
    - Identify potentially manipulated medical images.
    - Predict Real and Fake categories.
    - Display model confidence.
    - Generate Grad-CAM visual explanations.
    - Highlight high-activation image regions.
    - Generate SHA-256 image fingerprints.
    - Support multiple image analysis.
    - Maintain analysis history.
    - Generate downloadable PDF reports.
    """)

    st.warning(
        "This research prototype does not replace "
        "professional medical or forensic verification."
    )


# =====================================================
# 15. EXPLAINABLE AI
# =====================================================

elif page == "Explainable AI":

    st.header("🔍 Explainable AI")

    st.write("""
    Explainable AI provides visual explanations of the
    image regions that influence the model prediction.
    """)

    st.subheader("Grad-CAM Visualization")

    st.markdown("""
    - Displays a heatmap over the original medical image.
    - Highlights regions that contribute to the model output.
    - Helps users understand where the model is focusing.
    """)

    st.subheader("Suspicious Region Highlighting")

    st.markdown("""
    - Uses the Grad-CAM activation map.
    - Highlights high-activation regions in red.
    - Displays contours around selected activation areas.
    """)

    st.warning("""
    These visualizations show model attention. They do not
    confirm the exact manipulated pixels or prove that a
    highlighted region is fake.
    """)

    if st.session_state.results:

        st.subheader(
            "Previously Generated Explanations"
        )

        for item in st.session_state.results:

            with st.expander(
                item["File Name"]
            ):

                col1, col2 = st.columns(2)

                with col1:

                    st.image(
                        item["Image"],
                        caption="Original Image",
                        width="stretch"
                    )

                with col2:

                    if (
                        item.get("Heatmap Path")
                        and os.path.exists(
                            item["Heatmap Path"]
                            
                        )
                    ):

                        st.image(
                            item["Heatmap Path"],
                            caption="Grad-CAM Heatmap",
                            width="stretch"
                        )

                    else:

                        st.warning(
                            "Grad-CAM unavailable."
                        )

                localization_path = item.get(
                    "Localization Path"
                )

                if (
                    localization_path
                    and os.path.exists(localization_path)
                ):

                    st.image(
                        localization_path,
                        caption="Highlighted High-Activation Regions",
                        width="stretch"
                    )

                else:

                    st.warning(
                        "Region visualization unavailable."
                    )

    else:

        st.info(
            "Upload and analyze images from the Dashboard "
            "or Batch Image Analysis to view explanations."
        )


# =====================================================
# 16. ANALYSIS HISTORY
# =====================================================

elif page == "Analysis History":

    st.header("📚 Analysis History")

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            width="stretch"
        )

        st.download_button(
            "⬇️ Download History CSV",
            data=history_df.to_csv(index=False),
            file_name="analysis_history.csv",
            mime="text/csv"
        )

        if st.button("Clear History"):

            st.session_state.history = []

            st.success(
                "History cleared."
            )

            st.rerun()

    else:

        st.info(
            "No analysis history available."
        )


# =====================================================
# 17. MEDICAL IMAGE UPLOAD
# =====================================================

if page in ["Dashboard", "Batch Image Analysis"]:

    if page == "Dashboard":

        upload_mode = st.radio(
            "Choose Upload Mode",
            ["Single Image", "Multiple Images"],
            horizontal=True,
            key="upload_mode"
        )

    else:
        upload_mode = "Multiple Images"

    if upload_mode == "Single Image":

        st.subheader("Single Medical Image Upload")

        uploaded_files = st.file_uploader(
            "Upload a medical image",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=False,
            key="single_image"
        )

        files_to_process = (
            [uploaded_files]
            if uploaded_files is not None
            else []
        )

    else:

        st.subheader("Multiple Medical Image Upload")

        st.write(
            "Select multiple X-ray, MRI or CT images "
            "to analyze them together."
        )

        uploaded_files = st.file_uploader(
            "Select multiple medical images",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="multiple_images"
        )

        files_to_process = uploaded_files or []

    # =================================================
    # 18. PROCESS BUTTON
    # =================================================

    if files_to_process:

        st.success(
            f"{len(files_to_process)} image(s) selected."
        )

        if st.button(
            "🔬 Start AI Analysis",
            key="start_analysis"
        ):

            new_results = []

            progress_bar = st.progress(0)

            status_text = st.empty()

            for index, uploaded_file in enumerate(files_to_process):

                try:

                    image_bytes = uploaded_file.getvalue()

                    image = Image.open(
                        io.BytesIO(image_bytes)
                    )

                    image = ImageOps.exif_transpose(
                        image
                    ).convert("RGB")

                    status_text.write(
                        f"Analyzing {uploaded_file.name}..."
                    )

                    # AI PREDICTION

                    prediction, confidence = (
                        predict_medical_image(image)
                    )

                    # INTEGRITY SCORE

                    score = calculate_integrity(
                        confidence,
                        prediction
                    )

                    risk = risk_level(score)

                    # SHA-256

                    file_hash = calculate_hash(image_bytes)

                    # SAVE IMAGE

                    image_path = save_uploaded_image(
                        image,
                        uploaded_file.name
                    )

                    # GRAD-CAM

                    heatmap_path, heatmap_error = (
                        generate_gradcam(image_path)
                    )

                    # LOCALIZATION ONLY FOR FAKE

                    if str(prediction).strip().lower() == "fake":

                        localization_path, localization_error = (
                            generate_localization(image_path)
                        )

                    else:

                        localization_path = None
                        localization_error = None

                    # RESULT RECORD

                    record = {

                        "File Name": uploaded_file.name,
                        "Prediction": prediction,
                        "Confidence": round(confidence, 2),
                        "Integrity Score": round(score, 2),
                        "Risk Level": risk,
                        "File Size (KB)": round(
                            len(image_bytes) / 1024, 2
                        ),
                        "SHA-256": file_hash,
                        "Analysis Time": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "Image": image,
                        "Image Path": image_path,
                        "Heatmap Path": heatmap_path,
                        "GradCAM Error": heatmap_error,
                        "Localization Path": localization_path,
                        "Localization Error": localization_error
                    }

                    new_results.append(record)

                    history_record = {
                        key: value
                        for key, value in record.items()
                        if key not in [
                            "Image",
                            "Image Path",
                            "Heatmap Path",
                            "GradCAM Error",
                            "Localization Path",
                            "Localization Error"
                        ]
                    }

                    st.session_state.history.append(
                        history_record
                    )

                except Exception as error:

                    st.error(
                        f"Failed to process "
                        f"{uploaded_file.name}: {error}"
                    )

                finally:

                    progress_bar.progress(
                        (index + 1) / len(files_to_process)
                    )

            st.session_state.results = new_results

            status_text.success(
                "Analysis completed!"
            )

    else:

        st.info(
            "Upload medical images to start AI analysis."
        )

    # =================================================
    # 19. DISPLAY RESULTS
    # =================================================

    records = st.session_state.results

    if records:

        st.divider()

        st.header("📊 Analysis Summary")

        total = len(records)

        real_count = sum(
            1 for item in records
            if str(item["Prediction"]).lower() == "real"
        )

        fake_count = sum(
            1 for item in records
            if str(item["Prediction"]).lower() == "fake"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Images", total)
        col2.metric("REAL Images", real_count)
        col3.metric("FAKE Images", fake_count)

        # RESULTS TABLE

        st.subheader("Individual Predictions")

        results_df = pd.DataFrame([
            {
                "File Name": item["File Name"],
                "Prediction": item["Prediction"],
                "Confidence (%)": item["Confidence"],
                "Integrity Score (%)": item["Integrity Score"],
                "Risk Level": item["Risk Level"],
                "File Size (KB)": item["File Size (KB)"],
                "Analysis Time": item["Analysis Time"]
            }
            for item in records
        ])

        st.dataframe(
            results_df,
            width="stretch"
        )

        st.download_button(
            "⬇️ Download Batch CSV",
            data=results_df.to_csv(index=False),
            file_name="batch_results.csv",
            mime="text/csv"
        )

        # PREDICTION CHART

        st.subheader("📈 Prediction Distribution")

        chart_df = pd.DataFrame({
            "Category": ["REAL", "FAKE"],
            "Count": [real_count, fake_count]
        })

        fig = px.pie(
            chart_df,
            names="Category",
            values="Count",
            hole=0.55
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        # DETAILED RESULTS

        st.divider()

        st.header("🔬 Detailed Image Analysis")

        for index, item in enumerate(records):

            with st.expander(
                f'{item["File Name"]} - {item["Prediction"]}'
            ):

                col1, col2 = st.columns(2)

                with col1:

                    st.image(
                        item["Image"],
                        caption="Original Medical Image",
                        width="stretch"
                    )

                with col2:

                    if str(item["Prediction"]).lower() == "real":
                        st.success("✅ REAL IMAGE")

                    elif str(item["Prediction"]).lower() == "fake":
                        st.error("🚨 FAKE IMAGE")

                    else:
                        st.warning(
                            f'Prediction: {item["Prediction"]}'
                        )

                    st.metric(
                        "Model Confidence",
                        f'{item["Confidence"]:.2f}%'
                    )

                    st.progress(
                        min(max(item["Confidence"] / 100, 0), 1)
                    )

                    st.metric(
                        "Indicative Authenticity Score",
                        f'{item["Integrity Score"]:.2f}%'
                    )

                    st.write(
                        f'Risk Level: {item["Risk Level"]}'
                    )

                # GRAD-CAM

                st.divider()

                st.subheader("🧠 Explainable AI - Grad-CAM")

                if (
                    item.get("Heatmap Path")
                    and os.path.exists(item["Heatmap Path"])
                ):

                    st.image(
                        item["Heatmap Path"],
                        caption="Grad-CAM: Model Focus Visualization",
                        width="stretch"
                    )

                else:

                    st.warning("Grad-CAM could not be generated.")

                    if item.get("GradCAM Error"):
                        st.caption(item["GradCAM Error"])

                # LOCALIZATION

                st.divider()

                st.subheader("🚨 Suspicious Region Highlighting")

                localization_path = item.get("Localization Path")

                if (
                    localization_path
                    and os.path.exists(localization_path)
                ):

                    st.image(
                        localization_path,
                        caption="Highlighted High-Activation Regions",
                        width="stretch"
                    )

                else:

                    st.warning(
                        "Suspicious-region visualization unavailable."
                    )

                    if item.get("Localization Error"):
                        st.caption(item["Localization Error"])

                st.caption(
                    "Highlighted regions indicate areas influencing "
                    "the model prediction. They are not confirmed "
                    "manipulated pixels."
                )

                # SHA-256

                st.divider()

                st.subheader("🔐 Image Integrity Fingerprint")

                st.code(item["SHA-256"])

                st.caption(
                    "SHA-256 identifies the exact file contents. "
                    "It does not independently prove authenticity."
                )

                # AI EXPLANATION

                st.divider()

                st.subheader("📝 AI Analysis Explanation")

                st.write(
                    f'The hybrid model classified this image as '
                    f'"{item["Prediction"]}" with a confidence of '
                    f'{item["Confidence"]:.2f}%.'
                )

                st.write(
                    "The prediction is generated using spatial "
                    "and frequency-related image features."
                )

                # PDF REPORT

                st.divider()

                st.subheader("📄 Analysis Report")

                try:

                    pdf_file = create_pdf_report(item)

                    safe_name = os.path.splitext(
                        item["File Name"]
                    )[0]

                    st.download_button(
                        "⬇️ Download PDF Report",
                        data=pdf_file,
                        file_name=f"{safe_name}_report.pdf",
                        mime="application/pdf",
                        key=f"pdf_download_{index}"
                    )

                except Exception as error:

                    st.error(
                        f"PDF report generation failed: {error}"
                    )

        st.divider()

        st.caption(
            "Research prototype only. Not intended for standalone "
            "clinical or forensic decision-making."
        )
