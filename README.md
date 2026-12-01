# Facial Emotion Recognition using Deep Learning — CSE276 Group 19

## Team
- Prabha — 12517607
- Naveen Sai Varaprasad Reddy — 12518021
- Dhyan Krishna — 12518769

## Project overview
This academic prototype classifies a face image into one of the seven expression labels in FER-2013:
`angry, disgust, fear, happy, sad, surprise, neutral`.

**Important scope:** The model predicts dataset expression labels from a cropped face image. It does not determine a person's actual internal emotional state, intent, personality or mental health. Do not use it for hiring, grading, policing, access control, medical decisions or other consequential decisions.

## Dataset
Download FER-2013 from the Kaggle dataset page:
https://www.kaggle.com/datasets/msambare/fer2013

The expected CSV is `fer2013.csv` with columns:
- `emotion`: integer class label 0–6
- `pixels`: 48x48 grayscale pixel values separated by spaces
- `Usage`: Training / PublicTest / PrivateTest split

Place the downloaded CSV at `data/fer2013.csv`. The dataset is not bundled because of its size and licensing/redistribution considerations. Use it according to its source terms. If the downloaded archive contains a different CSV layout, inspect it and adjust `src/data_utils.py` accordingly.

## Environment setup
Python 3.10–3.13 is supported (`requirements.txt` uses `tensorflow>=2.15`).

### Windows PowerShell
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Exploratory Data Analysis (optional)
After placing `data/fer2013.csv`, inspect split counts, class imbalance, and sample 48×48 faces:
```bash
python eda.py --csv data/fer2013.csv
```
This writes:
- `models/dataset_summary.json`
- `models/eda_class_distribution.png`
- `models/eda_sample_grid.png`

## Train and evaluate
Baseline training run:
```bash
python train.py --csv data/fer2013.csv --epochs 25 --batch-size 64
```
Optional flags to experiment with data augmentation and class weighting (from the report's Future Scope):
```bash
python train.py --csv data/fer2013.csv --epochs 25 --batch-size 64 --augment --class-weight
```
The training script uses the `Usage` column: `Training` for training, `PublicTest` for validation and `PrivateTest` for final test. It saves the trained model under `models/` and writes:
- `models/fer2013_cnn.keras`
- `models/training_history.json`
- `models/classification_report.txt`
- `models/confusion_matrix.png`
- `models/training_curves.png`
- `models/per_class_metrics.png`
- `models/metrics.json`

Do not report metrics until this command has completed successfully on the actual downloaded dataset. Training time depends on hardware; a GPU is helpful but not mandatory.

## Run the demo application
Start the Streamlit dashboard (works both before training to view project/setup info, and after training for live inference):
```bash
streamlit run app.py
```
Features:
- **Image Upload**: Upload a face image; OpenCV Haar cascade detects the face, displays the cropped 48×48 grayscale input, and shows predicted class probabilities.
- **Live Webcam**: Capture a frame directly from your camera (`st.camera_input`) for live demonstration.
- **Evaluation & EDA**: Automatically visualizes `models/metrics.json`, training accuracy/loss curves, confusion matrix, and per-class F1 scores once trained.
- **Architecture & Ethics**: Documents the CNN layers, team roles, and responsible-use boundaries.

## Tests
```bash
python -m unittest discover -s tests -v
```

## Public Deployment
This repository is pre-configured for free public hosting on **Streamlit Community Cloud** and **Hugging Face Spaces** (via `.streamlit/config.toml`, `packages.txt`, `Dockerfile`, and `LICENSE`). See [DEPLOYMENT.md](DEPLOYMENT.md) for step-by-step publishing instructions.

## Project structure
```text
CSE276_Group19_FER_Codebase/
├── .streamlit/
│   └── config.toml       # Streamlit theme & public server settings
├── app.py
├── eda.py
├── train.py
├── requirements.txt
├── packages.txt          # System packages (libgl1, libglib2.0-0) for cloud hosts
├── Dockerfile            # Container config for Hugging Face Spaces / Docker hosts
├── DEPLOYMENT.md
├── LICENSE
├── README.md
├── DATASET_AND_ETHICS.md
├── src/
│   ├── __init__.py
│   ├── data_utils.py
│   └── model.py
├── data/                 # put fer2013.csv here; excluded from git
├── models/               # trained model, EDA plots, and evaluation outputs
└── tests/
    └── test_pipeline.py
```

## Reproducibility notes
- Random seeds are set in the training script (`--seed`, default `42`).
- Pixel values are normalized to `[0, 1]`.
- Images are reshaped to `48×48×1`.
- The CNN uses convolution, batch normalization, max pooling, dropout and a seven-class softmax output.
- `models/metrics.json` records the exact Python/TensorFlow versions and hardware used during training.

## Limitations
FER-2013 is a relatively small, posed-expression dataset and may not represent real-world lighting, camera quality, age groups, cultures or natural expressions. Class imbalance and label ambiguity can affect results. A predicted facial-expression category is not a reliable measurement of a person's true feelings. The prototype is for coursework demonstration only.
