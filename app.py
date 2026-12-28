
from pathlib import Path
import tempfile

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Brain Tumor.csv"
MODEL_PATH = BASE_DIR / "models" / "brain_tumor_cnn.keras"
CSS_PATH = BASE_DIR / "assets" / "style.css"

st.set_page_config(
    page_title="NEUROVISTA | Brain MRI Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. DESIGN SYSTEM
# ============================================================

CUSTOM_CSS = """
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --obsidian: #171321;
    --panel: #211c2e;
    --panel-light: #292337;
    --mint: #83E6C2;
    --lime: #D7F36B;
    --orchid: #B69CFF;
    --cream: #F3EFE7;
    --muted: #AFA7BD;
    --border: rgba(182,156,255,0.16);
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 85% 5%, rgba(182,156,255,0.09), transparent 28%),
        radial-gradient(circle at 10% 75%, rgba(131,230,194,0.06), transparent 30%),
        var(--obsidian);
    color: var(--cream);
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background: #1C1728;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 2rem;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--cream) !important;
}

p, label, span {
    color: var(--cream);
}

.hero {
    background: linear-gradient(120deg, #292237, #201b2c 65%, #26342f);
    border: 1px solid rgba(182,156,255,0.22);
    border-radius: 24px;
    padding: 34px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}

.hero:after {
    content: "◈";
    position: absolute;
    right: 45px;
    top: 5px;
    font-size: 130px;
    color: rgba(131,230,194,0.08);
}

.hero-kicker {
    color: var(--mint);
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(30px, 4vw, 48px);
    font-weight: 700;
    margin: 12px 0;
    color: var(--cream);
}

.hero-description {
    color: var(--muted);
    font-size: 15px;
    max-width: 680px;
    line-height: 1.8;
}

.section-label {
    color: var(--mint);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.section-heading {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 25px;
    font-weight: 600;
    color: var(--cream);
    margin-bottom: 18px;
}

.metric-card {
    background: linear-gradient(145deg, #292337, #211c2e);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 21px;
    min-height: 125px;
    transition: all 0.25s ease;
}

.metric-card:hover {
    transform: translateY(-4px);
    border-color: rgba(131,230,194,0.55);
}

.metric-label {
    color: var(--muted);
    font-size: 12px;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.metric-value {
    color: var(--mint);
    font-family: 'Space Grotesk', sans-serif;
    font-size: 30px;
    font-weight: 700;
    margin-top: 12px;
}

.metric-note {
    color: var(--muted);
    font-size: 11px;
    margin-top: 5px;
}

.panel {
    background: #211c2e;
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 22px;
    margin-bottom: 18px;
}

.status-pill {
    display: inline-block;
    padding: 6px 12px;
    border-radius: 30px;
    background: rgba(131,230,194,0.12);
    color: #83E6C2;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}

div[data-testid="stMetric"] {
    background: #211c2e;
    border: 1px solid var(--border);
    padding: 17px;
    border-radius: 16px;
}

div[data-testid="stMetricLabel"] {
    color: var(--muted);
}

div[data-testid="stMetricValue"] {
    color: var(--mint);
    font-family: 'Space Grotesk', sans-serif;
}

.stButton > button {
    background: linear-gradient(100deg, #83E6C2, #D7F36B);
    color: #171321;
    border: none;
    border-radius: 12px;
    padding: 11px 22px;
    font-weight: 700;
    transition: all 0.25s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(131,230,194,0.18);
    color: #171321;
}

.stTextInput input, .stSelectbox div[data-baseweb="select"] {
    background: #292337;
    color: var(--cream);
    border-color: var(--border);
}

[data-testid="stFileUploader"] {
    background: #211c2e;
    border: 1px dashed rgba(131,230,194,0.45);
    border-radius: 16px;
    padding: 15px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
}

hr {
    border-color: var(--border);
}

.footer {
    text-align: center;
    color: #82798f;
    font-size: 11px;
    padding: 25px 0 5px 0;
    letter-spacing: 1px;
}

</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Load the project's external CSS if it exists.
if CSS_PATH.exists():
    st.markdown(
        f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True
    )


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def section_heading(kicker, heading):
    st.markdown(
        f"""
        <div class="section-label">{kicker}</div>
        <div class="section-heading">{heading}</div>
        """,
        unsafe_allow_html=True
    )


def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def load_dataset():
    if not DATA_PATH.exists():
        return None

    return pd.read_csv(DATA_PATH)


def create_chart_layout(fig, height=350):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F3EFE7", family="DM Sans"),
        margin=dict(l=20, r=20, t=35, b=20),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F3EFE7")
        ),
        xaxis=dict(
            gridcolor="rgba(182,156,255,0.10)",
            zerolinecolor="rgba(182,156,255,0.10)"
        ),
        yaxis=dict(
            gridcolor="rgba(182,156,255,0.10)",
            zerolinecolor="rgba(182,156,255,0.10)"
        )
    )

    return fig


def save_uploaded_image(uploaded_file):
    suffix = Path(uploaded_file.name).suffix.lower()

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=suffix
    ) as temporary_file:

        temporary_file.write(uploaded_file.getvalue())
        return Path(temporary_file.name)


def get_prediction_details(image_path):
    from src.prediction import predict_mri

    return predict_mri(str(image_path))


# ============================================================
# 4. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 5px 5px 25px 5px;">
            <div style="font-size:12px; letter-spacing:3px;
                        color:#83E6C2; font-weight:700;">
                NEUROVISTA
            </div>
            <div style="font-size:11px; color:#AFA7BD;
                        margin-top:5px;">
                BRAIN MRI INTELLIGENCE
            </div>
            <div style="height:1px; background:rgba(182,156,255,0.2);
                        margin-top:22px;"></div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='font-size:10px; color:#AFA7BD; letter-spacing:2px;'>"
        "MAIN NAVIGATION</p>",
        unsafe_allow_html=True
    )

    pages = [
        "Overview",
        "MRI Prediction",
        "AI Explainability",
        "Model Performance",
        "Dataset Explorer",
        "About NEUROVISTA"
    ]

    selected_page = st.radio(
        "Navigate",
        pages,
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown(
        """
        <div style="background:#292337; padding:15px;
                    border-radius:14px;">
            <div style="color:#83E6C2; font-size:11px;
                        letter-spacing:1px; font-weight:700;">
                SYSTEM STATUS
            </div>
            <div style="color:#F3EFE7; font-size:13px;
                        margin-top:8px;">
                Educational AI Environment
            </div>
            <div style="color:#AFA7BD; font-size:11px;
                        margin-top:5px;">
                CNN • Grad-CAM • TensorFlow
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        "<div style='color:#82798f; font-size:10px; "
        "margin-top:25px;'>NEUROVISTA · VERSION 1.0</div>",
        unsafe_allow_html=True
    )


# ============================================================
# 5. DATASET INFORMATION
# ============================================================

df = load_dataset()

dataset_available = df is not None

if dataset_available:
    total_records = len(df)
    class_counts = df["Class"].value_counts().sort_index()
    number_of_classes = df["Class"].nunique()
else:
    total_records = 0
    class_counts = pd.Series(dtype=int)
    number_of_classes = 0


# ============================================================
# 6. OVERVIEW PAGE
# ============================================================

if selected_page == "Overview":

    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">Artificial Intelligence · Medical Imaging</div>
            <div class="hero-title">See Beyond the Image.</div>
            <div class="hero-description">
                An intelligent brain MRI classification environment
                powered by Convolutional Neural Networks, visual
                explainability and deep learning.
            </div>
            <div style="margin-top:20px;">
                <span class="status-pill">NEUROVISTA AI PLATFORM</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    section_heading("PLATFORM OVERVIEW", "Your intelligence dashboard")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "MRI Records",
            f"{total_records:,}" if dataset_available else "N/A",
            "Available dataset records"
        )

    with col2:
        metric_card(
            "Classes",
            str(number_of_classes) if dataset_available else "N/A",
            "Classification categories"
        )

    with col3:
        metric_card(
            "Input Size",
            "128 × 128",
            "Standardized image resolution"
        )

    with col4:
        metric_card(
            "CNN Model",
            "2-Class",
            "Softmax classification"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns([1.2, 1])

    with left:

        section_heading("DATA DISTRIBUTION", "Class composition")

        if dataset_available and "Class" in df.columns:

            distribution = (
                df["Class"]
                .value_counts()
                .sort_index()
                .reset_index()
            )

            distribution.columns = ["Class", "Records"]
            distribution["Class"] = distribution["Class"].astype(str)

            fig = px.pie(
                distribution,
                names="Class",
                values="Records",
                hole=0.68,
                color_discrete_sequence=["#83E6C2", "#B69CFF"]
            )

            fig.update_traces(
                textposition="outside",
                textinfo="label+percent",
                marker=dict(line=dict(color="#171321", width=3))
            )

            fig.add_annotation(
                text=f"{total_records:,}<br><sup>Records</sup>",
                showarrow=False,
                font=dict(size=19, color="#F3EFE7")
            )

            st.plotly_chart(
                create_chart_layout(fig, 370),
                use_container_width=True
            )

        else:
            st.info("Dataset not found. Check the CSV location.")

    with right:

        section_heading("PROJECT CAPABILITIES", "Intelligence modules")

        modules = [
            ("01", "MRI Classification", "CNN-based binary prediction"),
            ("02", "Visual Explainability", "Grad-CAM heatmap visualization"),
            ("03", "Model Evaluation", "Classification performance metrics"),
            ("04", "Dataset Exploration", "Statistical dataset inspection")
        ]

        for number, title, description in modules:

            st.markdown(
                f"""
                <div class="panel" style="padding:15px 18px;">
                    <div style="display:flex; gap:15px; align-items:center;">
                        <div style="color:#83E6C2; font-size:20px;
                                    font-weight:700;">{number}</div>
                        <div>
                            <div style="font-weight:600; color:#F3EFE7;">
                                {title}
                            </div>
                            <div style="font-size:12px; color:#AFA7BD;
                                        margin-top:4px;">
                                {description}
                            </div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("---")

    section_heading("WORKFLOW", "From MRI to model insight")

    workflow_cols = st.columns(4)

    workflow = [
        ("01", "Upload", "Provide a brain MRI image."),
        ("02", "Preprocess", "Resize and normalize the image."),
        ("03", "Predict", "Generate the CNN class prediction."),
        ("04", "Explain", "Explore the Grad-CAM visualization.")
    ]

    for column, (number, title, description) in zip(workflow_cols, workflow):

        with column:
            st.markdown(
                f"""
                <div class="panel">
                    <div style="color:#B69CFF; font-size:12px;">
                        STEP {number}
                    </div>
                    <div style="font-size:18px; font-weight:700;
                                margin-top:12px;">
                        {title}
                    </div>
                    <div style="font-size:12px; color:#AFA7BD;
                                margin-top:8px;">
                        {description}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )


# ============================================================
# 7. MRI PREDICTION PAGE
# ============================================================

elif selected_page == "MRI Prediction":

    section_heading("AI CLASSIFICATION", "Brain MRI prediction")

    st.markdown(
        """
        Upload an MRI image to generate a prediction using the
        trained NEUROVISTA convolutional neural network.
        """,
        help="The system supports common image formats."
    )

    uploaded_file = st.file_uploader(
        "Upload MRI image",
        type=["jpg", "jpeg", "png", "bmp"],
        help="Choose a brain MRI image from your computer."
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns([1, 1])

        with left:

            st.markdown("### Uploaded MRI")

            st.image(
                image,
                caption=uploaded_file.name,
                use_container_width=True
            )

            st.caption(
                f"Original dimensions: {image.width} × {image.height}"
            )

        with right:

            st.markdown("### Classification")

            if not MODEL_PATH.exists():

                st.error(
                    "Trained model not found. Please train the CNN first "
                    "using python train_model.py."
                )

            else:

                if st.button(
                    "Analyse MRI",
                    use_container_width=True
                ):

                    temporary_path = None

                    try:

                        with st.spinner(
                            "NEUROVISTA is processing the MRI..."
                        ):

                            temporary_path = save_uploaded_image(
                                uploaded_file
                            )

                            result = get_prediction_details(
                                temporary_path
                            )

                            raw_class = result["predicted_class"]

                            st.write("DEBUG - Prediction result:", repr(result))
                            st.write("DEBUG - Class value:", repr(raw_class))
                            st.write("DEBUG - Class type:", type(raw_class).__name__)

                            if isinstance(raw_class, str):
                                predicted_class = int(
                                    raw_class.replace("Class", "").strip()
                                )
                            else:
                                predicted_class = int(raw_class)
                        confidence = float(result["confidence"])

                        st.session_state["last_prediction"] = result
                        st.session_state["last_image_path"] = str(
                            temporary_path
                        )
                        st.session_state["last_image_name"] = (
                            uploaded_file.name
                        )

                        st.success("Prediction generated successfully.")

                        st.markdown(
                            f"""
                            <div class="panel">
                                <div class="metric-label">
                                    PREDICTED CATEGORY
                                </div>
                                <div style="font-size:32px;
                                            color:#83E6C2;
                                            font-weight:700;
                                            margin-top:12px;">
                                    Class {predicted_class}
                                </div>
                                <div style="color:#AFA7BD;
                                            margin-top:8px;">
                                    Model confidence
                                </div>
                                <div style="font-size:28px;
                                            color:#D7F36B;
                                            margin-top:5px;">
                                    {confidence * 100:.2f}%
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        probability_0 = float(
                            result["class_0_probability"]
                        )
                        probability_1 = float(
                            result["class_1_probability"]
                        )

                        probability_df = pd.DataFrame({
                            "Class": ["Class 0", "Class 1"],
                            "Probability": [
                                probability_0,
                                probability_1
                            ]
                        })

                        fig = px.bar(
                            probability_df,
                            x="Class",
                            y="Probability",
                            color="Class",
                            color_discrete_sequence=[
                                "#83E6C2",
                                "#B69CFF"
                            ],
                            text=probability_df["Probability"].map(
                                lambda value: f"{value * 100:.1f}%"
                            )
                        )

                        fig.update_layout(
                            yaxis=dict(range=[0, 1]),
                            showlegend=False
                        )

                        st.plotly_chart(
                            create_chart_layout(fig, 280),
                            use_container_width=True
                        )

                        st.warning(
                            "Class 0 and Class 1 are dataset labels. "
                            "Their medical meaning has not yet been "
                            "verified from the dataset documentation."
                        )

                    except Exception as error:

                        st.error(f"Prediction failed: {error}")

                    finally:

                        if temporary_path is not None:
                            # Keep the file for Grad-CAM if prediction succeeded.
                            if "last_image_path" not in st.session_state:
                                temporary_path.unlink(missing_ok=True)


    else:

        st.markdown(
            """
            <div class="panel" style="text-align:center; padding:35px;">
                <div style="font-size:40px; color:#83E6C2;">◈</div>
                <div style="font-size:18px; font-weight:600;
                            margin-top:12px;">
                    Awaiting MRI input
                </div>
                <div style="color:#AFA7BD; font-size:13px;
                            margin-top:8px;">
                    Upload an image to begin the classification workflow.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


# ============================================================
# 8. AI EXPLAINABILITY PAGE
# ============================================================

elif selected_page == "AI Explainability":

    section_heading("MODEL INTERPRETATION", "Inside the neural network")

    st.markdown(
        """
        Grad-CAM helps visualize image regions that contribute
        to the model's selected class prediction. It is an
        explanatory visualization, not proof of a tumour or
        a clinical diagnosis.
        """
    )

    last_image_path = st.session_state.get("last_image_path")

    if not last_image_path or not Path(last_image_path).exists():

        st.info(
            "First generate a prediction from the MRI Prediction page. "
            "Then return here to view its Grad-CAM explanation."
        )

    elif not MODEL_PATH.exists():

        st.error("The trained model is not available.")

    else:

        if st.button("Generate Grad-CAM", use_container_width=True):

            try:

                from src.explainability import explain_prediction

                with st.spinner("Generating visual explanation..."):

                    explanation = explain_prediction(last_image_path)

                st.session_state["last_explanation"] = explanation

                st.success("Grad-CAM visualization generated.")

            except Exception as error:

                st.error(f"Explainability error: {error}")

        explanation = st.session_state.get("last_explanation")

        if explanation is not None:

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("### Original MRI")

                st.image(
                    explanation["original_image"],
                    use_container_width=True
                )

            with col2:

                st.markdown("### Grad-CAM overlay")

                st.image(
                    explanation["overlay"],
                    use_container_width=True
                )

            st.markdown(
                f"""
                <div class="panel">
                    <div class="metric-label">EXPLAINED CLASS</div>
                    <div class="metric-value">
                        Class {explanation["predicted_class"]}
                    </div>
                    <div class="metric-note">
                        Highlighted regions represent model activation,
                        not a confirmed medical finding.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )


# ============================================================
# 9. MODEL PERFORMANCE PAGE
# ============================================================

elif selected_page == "Model Performance":

    section_heading("MODEL EVALUATION", "Performance intelligence")

    if not MODEL_PATH.exists():

        st.warning(
            "The trained model has not been found. "
            "Run python train_model.py first."
        )

    else:

        st.markdown(
            """
            Performance metrics below are calculated on the
            validation split currently defined in preprocessing.py.
            This is not an independent final test evaluation.
            """
        )

        if st.button("Evaluate model", use_container_width=True):

            try:

                import tensorflow as tf
                from sklearn.metrics import (
                    accuracy_score,
                    precision_score,
                    recall_score,
                    f1_score,
                    confusion_matrix,
                    roc_auc_score
                )
                from src.preprocessing import create_datasets

                with st.spinner("Evaluating model..."):

                    model = tf.keras.models.load_model(
                        MODEL_PATH
                    )

                    _, validation_data = create_datasets()

                    y_true = []
                    y_probabilities = []

                    for images, labels in validation_data:

                        probabilities = model.predict(
                            images,
                            verbose=0
                        )

                        y_true.extend(labels.numpy().tolist())
                        y_probabilities.extend(
                            probabilities.tolist()
                        )

                    y_true = np.array(y_true)
                    y_probabilities = np.array(y_probabilities)

                    y_pred = np.argmax(
                        y_probabilities,
                        axis=1
                    )

                    metrics = {
                        "Accuracy": accuracy_score(y_true, y_pred),
                        "Precision": precision_score(
                            y_true, y_pred, zero_division=0
                        ),
                        "Recall": recall_score(
                            y_true, y_pred, zero_division=0
                        ),
                        "F1 Score": f1_score(
                            y_true, y_pred, zero_division=0
                        )
                    }

                    try:
                        metrics["ROC-AUC"] = roc_auc_score(
                            y_true,
                            y_probabilities[:, 1]
                        )
                    except ValueError:
                        metrics["ROC-AUC"] = np.nan

                    matrix = confusion_matrix(
                        y_true,
                        y_pred,
                        labels=[0, 1]
                    )

                    st.session_state["evaluation_metrics"] = metrics
                    st.session_state["confusion_matrix"] = matrix

                st.success("Model evaluation completed.")

            except Exception as error:

                st.error(f"Evaluation failed: {error}")

        metrics = st.session_state.get("evaluation_metrics")

        if metrics:

            metric_columns = st.columns(5)

            for column, (name, value) in zip(
                metric_columns,
                metrics.items()
            ):

                with column:
                    st.metric(
                        name,
                        f"{value * 100:.2f}%"
                        if pd.notna(value) else "N/A"
                    )

            st.markdown("<br>", unsafe_allow_html=True)

            matrix = st.session_state.get("confusion_matrix")

            if matrix is not None:

                section_heading(
                    "CLASSIFICATION ANALYSIS",
                    "Confusion matrix"
                )

                fig = px.imshow(
                    matrix,
                    text_auto=True,
                    x=["Predicted 0", "Predicted 1"],
                    y=["Actual 0", "Actual 1"],
                    color_continuous_scale=[
                        "#211C2E",
                        "#83E6C2"
                    ],
                    aspect="auto"
                )

                fig.update_layout(
                    height=400,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#F3EFE7")
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )


# ============================================================
# 10. DATASET EXPLORER PAGE
# ============================================================

elif selected_page == "Dataset Explorer":

    section_heading("DATA INTELLIGENCE", "Explore the MRI dataset")

    if not dataset_available:

        st.error(
            "Brain Tumor.csv was not found in the project's data folder."
        )

    else:

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Records", f"{len(df):,}")

        with col2:
            st.metric("Total Features", len(df.columns))

        with col3:
            st.metric(
                "Missing Values",
                int(df.isnull().sum().sum())
            )

        st.markdown("<br>", unsafe_allow_html=True)

        section_heading("RAW DATA", "Dataset preview")

        st.dataframe(
            df.head(100),
            use_container_width=True,
            hide_index=True
        )

        section_heading("FEATURE ANALYSIS", "Numerical feature distribution")

        numeric_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        numeric_features = [
            column for column in numeric_columns
            if column != "Class"
        ]

        if numeric_features:

            selected_feature = st.selectbox(
                "Select a feature",
                numeric_features
            )

            fig = px.histogram(
                df,
                x=selected_feature,
                color="Class" if "Class" in df.columns else None,
                marginal="box",
                barmode="overlay",
                opacity=0.75,
                color_discrete_sequence=[
                    "#83E6C2",
                    "#B69CFF"
                ]
            )

            st.plotly_chart(
                create_chart_layout(fig, 400),
                use_container_width=True
            )

        section_heading("DATA QUALITY", "Column information")

        quality = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values,
            "Unique Values": df.nunique().values
        })

        st.dataframe(
            quality,
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# 11. ABOUT PAGE
# ============================================================

elif selected_page == "About NEUROVISTA":

    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">THE PROJECT</div>
            <div class="hero-title">NEUROVISTA</div>
            <div class="hero-description">
                An educational deep learning project exploring
                brain MRI image classification and visual
                interpretation through artificial intelligence.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    section_heading("TECHNOLOGY STACK", "The intelligence behind the platform")

    technologies = [
        ("TensorFlow / Keras", "Deep learning and CNN architecture"),
        ("OpenCV", "Image processing and visualization"),
        ("NumPy & Pandas", "Numerical and dataset operations"),
        ("Scikit-learn", "Model evaluation"),
        ("Plotly", "Interactive data visualization"),
        ("Streamlit", "Interactive application interface"),
        ("Grad-CAM", "Visual model explainability")
    ]

    for name, description in technologies:

        st.markdown(
            f"""
            <div class="panel" style="padding:14px 18px;">
                <div style="font-weight:700; color:#83E6C2;">
                    {name}
                </div>
                <div style="font-size:12px; color:#AFA7BD;
                            margin-top:5px;">
                    {description}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")

    section_heading("IMPORTANT DISCLAIMER", "Educational use only")

    st.warning(
        "NEUROVISTA is an educational AI project, not a medical "
        "device or diagnostic system. Its predictions and Grad-CAM "
        "visualizations must not be used to diagnose, rule out, "
        "or make treatment decisions about any medical condition. "
        "Consult qualified medical professionals for medical advice."
    )


# ============================================================
# 12. FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        NEUROVISTA · BRAIN MRI INTELLIGENCE PLATFORM
        <br><br>
        BUILT WITH DEEP LEARNING AND VISUAL EXPLAINABILITY
    </div>
    """,
    unsafe_allow_html=True
)
