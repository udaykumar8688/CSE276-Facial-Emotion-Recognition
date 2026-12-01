import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

from src.data_utils import (
    CLASS_NAMES,
    annotate_face_box,
    detect_faces_rgb,
    preprocess_grayscale_face,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "fer2013_cnn.keras"
DATASET_PATH = BASE_DIR / "data" / "fer2013.csv"
MODELS_DIR = BASE_DIR / "models"

EMOTION_BADGES = {
    "angry": "😠 Angry",
    "disgust": "🤢 Disgust",
    "fear": "😨 Fear",
    "happy": "😄 Happy",
    "sad": "😢 Sad",
    "surprise": "😲 Surprise",
    "neutral": "😐 Neutral",
}

st.set_page_config(
    page_title="Group 19 Facial Expression Classifier",
    page_icon="🙂",
    layout="wide",
)


@st.cache_resource
def load_trained_model():
    """Load the saved Keras CNN model from disk once per session."""
    return tf.keras.models.load_model(MODEL_PATH)


def load_json_if_exists(path: Path):
    """Read a JSON file if present, returning None otherwise."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def render_prediction_panel(
    pil_image: Image.Image,
    scale_factor: float,
    min_neighbors: int,
    confidence_threshold: float,
) -> None:
    """Run face detection, 48x48 preprocessing, and CNN inference on an uploaded or captured image."""
    rgb_image = np.array(pil_image.convert("RGB"))
    boxes, gray = detect_faces_rgb(
        rgb_image,
        scale_factor=scale_factor,
        min_neighbors=min_neighbors,
    )

    if not boxes:
        st.error(
            "No face detected. Try a clear, front-facing image with even lighting."
        )
        st.image(rgb_image, caption="Input image (no face detected)", use_container_width=True)
        return

    face_index = 0
    if len(boxes) > 1:
        face_index = st.selectbox(
            f"Detected {len(boxes)} faces (sorted largest first). Select face to classify:",
            options=list(range(len(boxes))),
            format_func=lambda idx: f"Face #{idx + 1} ({boxes[idx][2]}x{boxes[idx][3]} px)",
        )

    box = boxes[face_index]
    x, y, w, h = box
    gray_crop = gray[y : y + h, x : x + w]
    model_input = preprocess_grayscale_face(gray_crop)

    model = load_trained_model()
    probabilities = model.predict(model_input, verbose=0)[0]
    best_idx = int(np.argmax(probabilities))
    best_label = CLASS_NAMES[best_idx]
    best_conf = float(probabilities[best_idx])

    annotated = annotate_face_box(
        rgb_image,
        box,
        f"{best_label.title()} ({best_conf * 100:.1f}%)",
    )

    col_img, col_crop, col_pred = st.columns([1.4, 0.8, 1.3])
    with col_img:
        st.image(annotated, caption="Detected Face & Prediction", use_container_width=True)
    with col_crop:
        crop_preview = (model_input.squeeze() * 255.0).astype("uint8")
        st.image(
            crop_preview,
            caption="48x48 Grayscale Input to CNN",
            use_container_width=True,
        )
    with col_pred:
        st.metric(
            label="Predicted Dataset Label",
            value=EMOTION_BADGES.get(best_label, best_label.title()),
            delta=f"{best_conf * 100:.1f}% confidence",
        )
        if best_conf < confidence_threshold:
            st.warning(
                f"Low confidence ({best_conf * 100:.1f}% < {confidence_threshold * 100:.0f}% threshold). "
                "Expression may be ambiguous or affected by lighting/pose."
            )
        st.caption(
            "Model classification of FER-2013 expression category only — not a reliable "
            "measurement of a person's true internal emotion."
        )

        prob_df = pd.DataFrame(
            {
                "Expression": [c.title() for c in CLASS_NAMES],
                "Probability (%)": [round(float(p) * 100.0, 2) for p in probabilities],
            }
        ).sort_values("Probability (%)", ascending=False)
        st.bar_chart(prob_df.set_index("Expression")["Probability (%)"])
        st.dataframe(prob_df, hide_index=True, use_container_width=True)


def render_sidebar():
    """Render sidebar status indicators, detection settings, and ethical scope notice."""
    with st.sidebar:
        st.header("CSE276 · Group 19")
        st.caption("Facial Emotion Recognition using Deep Learning")

        st.subheader("Project Status")
        if MODEL_PATH.exists():
            st.success("Trained CNN model loaded")
            if DATASET_PATH.exists():
                st.caption("Local dataset: data/fer2013.csv detected")
            else:
                st.caption("FER-2013 CSV is excluded from public hosting per dataset terms.")
        else:
            st.info("Model not trained yet")
            if DATASET_PATH.exists():
                st.success("Dataset found: data/fer2013.csv")
            else:
                st.warning("Dataset missing: data/fer2013.csv")

        st.divider()
        st.subheader("Face Detection Settings")
        scale_factor = st.slider("Haar scaleFactor", 1.05, 1.40, 1.10, 0.05)
        min_neighbors = st.slider("Haar minNeighbors", 3, 10, 5, 1)
        confidence_threshold = st.slider("Low-confidence threshold", 0.20, 0.80, 0.45, 0.05)

        st.divider()
        st.caption(
            "Privacy note: Uploaded or captured frames are processed in memory only and are not saved to disk."
        )
    return scale_factor, min_neighbors, confidence_threshold


def render_evaluation_tab() -> None:
    """Display saved PrivateTest metrics, training curves, confusion matrix, and EDA charts."""
    metrics = load_json_if_exists(MODELS_DIR / "metrics.json")
    history = load_json_if_exists(MODELS_DIR / "training_history.json")
    report_path = MODELS_DIR / "classification_report.txt"

    if metrics is None:
        st.info("No evaluation artifacts found yet in `models/`.")
        st.markdown(
            """
            ### How to train & generate evaluation results
            1. Download `fer2013.csv` from [Kaggle FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) and place it at `data/fer2013.csv`.
            2. *(Optional)* Run exploratory data analysis:
               ```bash
               python eda.py --csv data/fer2013.csv
               ```
            3. Train the CNN and evaluate on `PrivateTest`:
               ```bash
               python train.py --csv data/fer2013.csv --epochs 25 --batch-size 64
               ```
               *(Tip: add `--augment --class-weight` to test data augmentation and class balancing.)*
            """
        )
    else:
        st.subheader("PrivateTest Evaluation Summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        c2.metric("Macro Precision", f"{metrics['precision_macro'] * 100:.2f}%")
        c3.metric("Macro Recall", f"{metrics['recall_macro'] * 100:.2f}%")
        c4.metric("Macro F1-Score", f"{metrics['f1_macro'] * 100:.2f}%")

        st.caption(
            f"Epochs completed: {metrics.get('epochs_completed')} / {metrics.get('epochs_requested')} | "
            f"Test samples: {metrics.get('test_samples')} | "
            f"Augmentation: {metrics.get('augment', False)} | "
            f"Class weights: {metrics.get('class_weight', False)}"
        )

        if history:
            st.subheader("Training & Validation History")
            hist_col1, hist_col2 = st.columns(2)
            with hist_col1:
                acc_df = pd.DataFrame(
                    {
                        k: history[k]
                        for k in ("accuracy", "val_accuracy")
                        if k in history
                    }
                )
                if not acc_df.empty:
                    st.line_chart(acc_df)
            with hist_col2:
                loss_df = pd.DataFrame(
                    {
                        k: history[k]
                        for k in ("loss", "val_loss")
                        if k in history
                    }
                )
                if not loss_df.empty:
                    st.line_chart(loss_df)

        plot_col1, plot_col2 = st.columns(2)
        cm_img = MODELS_DIR / "confusion_matrix.png"
        per_class_img = MODELS_DIR / "per_class_metrics.png"
        if cm_img.exists():
            with plot_col1:
                st.image(str(cm_img), caption="PrivateTest Confusion Matrix", use_container_width=True)
        if per_class_img.exists():
            with plot_col2:
                st.image(str(per_class_img), caption="Per-Class Precision, Recall & F1", use_container_width=True)

        if report_path.exists():
            with st.expander("View Full Scikit-Learn Classification Report"):
                st.code(report_path.read_text(encoding="utf-8"), language="text")

        if "environment" in metrics:
            with st.expander("Run Environment & Provenance"):
                st.json(metrics["environment"])

    eda_dist = MODELS_DIR / "eda_class_distribution.png"
    eda_grid = MODELS_DIR / "eda_sample_grid.png"
    if eda_dist.exists() or eda_grid.exists():
        st.divider()
        st.subheader("Dataset Exploratory Analysis (EDA)")
        if eda_dist.exists():
            st.image(str(eda_dist), caption="FER-2013 Split Class Distribution", use_container_width=True)
        if eda_grid.exists():
            st.image(str(eda_grid), caption="Sample 48x48 Training Images", use_container_width=True)


def render_overview_tab() -> None:
    """Display project metadata, CNN architecture summary, team credits, and ethics notes."""
    st.subheader("Team — CSE276 Group 19")
    team_df = pd.DataFrame(
        [
            {"Name": "Prabha", "Registration ID": "12517607", "Focus": "Dataset acquisition, inspection & preprocessing validation"},
            {"Name": "Naveen Sai Varaprasad Reddy", "Registration ID": "12518021", "Focus": "CNN architecture, training pipeline & integration"},
            {"Name": "Dhyan Krishna", "Registration ID": "12518769", "Focus": "Testing, evaluation analysis, Streamlit demo & report"},
        ]
    )
    st.table(team_df)

    st.subheader("CNN Architecture Summary")
    st.markdown(
        """
        - **Input**: `48 × 48 × 1` normalized grayscale face crop (`[0, 1]`)
        - **Block 1**: 2× `Conv2D(32, 3×3, same)` + `BatchNormalization` + `ReLU` → `MaxPooling2D(2×2)` → `Dropout(0.25)`
        - **Block 2**: 2× `Conv2D(64, 3×3, same)` + `BatchNormalization` + `ReLU` → `MaxPooling2D(2×2)` → `Dropout(0.25)`
        - **Block 3**: 2× `Conv2D(128, 3×3, same)` + `BatchNormalization` + `ReLU` → `MaxPooling2D(2×2)` → `Dropout(0.25)`
        - **Classifier Head**: `Flatten` → `Dense(256, relu)` → `Dropout(0.50)` → `Dense(7, softmax)`
        - **Training**: Adam optimizer, `sparse_categorical_crossentropy`, `EarlyStopping`, `ReduceLROnPlateau`
        """
    )

    st.subheader("Responsible Use & Limitations")
    st.markdown(
        """
        - Predicts **seven FER-2013 dataset expression labels** (`angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`).
        - Facial expressions do **not** reliably reveal internal feelings, intentions, or mental health.
        - **Coursework demonstration only** — do not use for hiring, grading, policing, healthcare, or access control.
        - FER-2013 is imbalanced (for example, `happy` has ~16× more training images than `disgust`) and consists of small `48×48` grayscale faces.
        """
    )


def main() -> None:
    st.title("🙂 Facial Expression Recognition using Deep Learning")
    st.caption("CSE276 · Group 19 · FER-2013 CNN Academic Prototype")
    st.warning(
        "This model predicts one of seven dataset expression labels. It cannot determine a person's "
        "true internal feelings. Coursework demonstration only; do not use for decisions about people."
    )

    scale_factor, min_neighbors, confidence_threshold = render_sidebar()

    tab_upload, tab_webcam, tab_eval, tab_overview = st.tabs(
        [
            "📷 Image Upload",
            "🎥 Live Webcam",
            "📊 Evaluation & EDA",
            "ℹ️ Architecture & Ethics",
        ]
    )

    with tab_upload:
        uploaded = st.file_uploader(
            "Upload a face image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"]
        )
        if not MODEL_PATH.exists():
            st.info(
                "Train the model first to enable predictions: `python train.py --csv data/fer2013.csv`"
            )
        elif uploaded is not None:
            image = Image.open(uploaded)
            render_prediction_panel(
                image, scale_factor, min_neighbors, confidence_threshold
            )
        else:
            st.write("Upload a front-facing photo to detect a face and view expression probabilities.")

    with tab_webcam:
        camera_frame = st.camera_input("Capture a frame from your webcam")
        if not MODEL_PATH.exists():
            st.info(
                "Train the model first to enable live webcam classification: `python train.py --csv data/fer2013.csv`"
            )
        elif camera_frame is not None:
            image = Image.open(camera_frame)
            render_prediction_panel(
                image, scale_factor, min_neighbors, confidence_threshold
            )
        else:
            st.write("Click **Take Photo** above to run live facial expression recognition.")

    with tab_eval:
        render_evaluation_tab()

    with tab_overview:
        render_overview_tab()


if __name__ == "__main__":
    main()
