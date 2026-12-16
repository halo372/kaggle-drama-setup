# AutoDrama Studio (`kaggle-drama-setup`)

Streamlit control panel for **LTX-2.5 22B Distilled** (video + synchronized audio in one pass) running remotely on **Kaggle GPU T4 x2**.

## Architecture

1. **Story → Shot List**: Uses Google Gemini (`google-genai`) to convert a story outline into structured scenes with dialogue, camera cues, and sound cues.
2. **Remote GPU Render**: `notebook_template.py` splices a headless batch driver into `ltx_base.ipynb` and pushes it to Kaggle with `NvidiaTeslaT4` (`GPU T4 x2`) + Internet enabled.
3. **Post-Processing & Delivery**: The Kaggle notebook stitches clips, normalizes loudness, burns captions (`faster-whisper`), and returns `final_episode.mp4`, `captions.srt`, `thumbnail.jpg`, and `scenes.json` back to the dashboard.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), select this repository, branch `main`, and main file `app.py` (Python 3.12 recommended).
3. In **App settings → Secrets**, paste the contents of `secrets.toml.example` with your real keys:
   ```toml
   GEMINI_API_KEY  = "your-gemini-key"
   KAGGLE_USERNAME = "your-kaggle-username"
   KAGGLE_KEY      = "your-kaggle-api-key"
   ```
4. Ensure your Kaggle account is **phone-verified** so remote GPU T4 x2 and Internet-enabled notebooks are allowed.

## Run Locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
mkdir -p .streamlit
cp secrets.toml.example .streamlit/secrets.toml
# Edit .streamlit/secrets.toml with your keys
streamlit run app.py
```
