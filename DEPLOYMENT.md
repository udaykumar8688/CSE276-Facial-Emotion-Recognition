# Public Deployment Guide — CSE276 Group 19 FER

This repository is pre-configured for free public hosting on **Streamlit Community Cloud** and **Hugging Face Spaces**.

## Before Pushing to GitHub

1. **Train the model locally first** (recommended so public visitors can test live predictions and view real metrics):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   python eda.py --csv data/fer2013.csv
   python train.py --csv data/fer2013.csv --epochs 25 --batch-size 64
   ```
2. **Verify `data/fer2013.csv` is NOT staged**:
   `.gitignore` automatically excludes `data/*.csv` and `data/*.zip` so the Kaggle dataset is never pushed publicly, while allowing the trained model and evaluation plots under `models/` to be committed.
3. **Commit and push to a public GitHub repository**:
   ```powershell
   git status
   git add .
   git commit -m "Prepare CSE276 Group 19 FER project for public deployment"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo-name>.git
   git push -u origin main
   ```

---

## Option 1: Streamlit Community Cloud (Easiest)

Files already configured:
- `app.py` (main entrypoint)
- `requirements.txt` (Python dependencies)
- `packages.txt` (`libgl1`, `libglib2.0-0` for OpenCV)
- `.streamlit/config.toml` (headless server, theme, 10 MB upload limit)

Steps:
1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **New app** → choose your public GitHub repository and branch (`main`).
3. Set **Main file path** to `app.py`.
4. Under **Advanced settings**, select **Python 3.11** (recommended for TensorFlow) and click **Deploy**.
5. Share the generated `https://<your-app>.streamlit.app` link publicly!

---

## Option 2: Hugging Face Spaces (Docker SDK)

Files already configured:
- `Dockerfile` (Python 3.11-slim, non-root user, exposes port `7860`, runs Streamlit)
- `.dockerignore`

Steps:
1. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces) and choose **Docker** as the Space SDK (Blank template).
2. Add the Space as a git remote and push:
   ```powershell
   git remote add hf https://huggingface.co/spaces/<your-hf-username>/<your-space-name>
   git push hf main
   ```
3. Wait for the Docker build to finish and share your public `https://huggingface.co/spaces/<your-hf-username>/<your-space-name>` URL!
