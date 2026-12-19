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

## Save GPU Hours (Avoid Re-Downloading ~40 GB Every Run)

Batch runs via `kaggle kernels push` start in a fresh container where `/kaggle/tmp` is empty. To avoid spending GPU quota re-downloading the 40 GB weights on every request:

1. Upload or save the LTX-2.5 `.safetensors` + Gemma tokenizer files into one or more private **Kaggle Datasets** (you can build them from a **CPU-only** Kaggle notebook with `enable_gpu=False` so it uses **0 GPU quota**).
2. In the Streamlit sidebar under **Kaggle → Cached model datasets**, enter your dataset slug(s), e.g. `username/ltx25-weights-1, username/ltx25-weights-2`.
3. `Step 1` automatically scans `/kaggle/input` and copies any matching weight files to local scratch (`/kaggle/tmp/ltx25_models`) instead of downloading them from Hugging Face (copying, not symlinking, avoids slow/stalling FUSE reads while MMGP loads the model). If the weights dataset is not attached, `Step 1` fails immediately with a clear error instead of falling back to a ~40 GB download during a GPU session; the dashboard also blocks GPU pushes until a dataset slug is configured.

Each finished scene is saved to `/kaggle/working/clips/` as soon as it is rendered, so completed scenes survive a cancelled or timed-out run in the Kaggle Output. When stitching succeeds, those intermediate clips are removed and `/kaggle/working` keeps only `final_episode.mp4`, `captions.srt`, `thumbnail.jpg`, `scenes.json`, and `result.json`.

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
