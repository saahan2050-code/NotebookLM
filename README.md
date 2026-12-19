# 📓 Notebook AI – a NotebookLM-style app (Streamlit + Gemini Flash)

Upload your own documents, then chat with them, generate study material, and even turn them into an audio "podcast". Answers are **grounded in your sources** and include citations like `[S1]` or `[S2, p.4]`.

## Features

| Area | What you get |
|---|---|
| 📚 **Sources** | Upload PDF, Word (.docx), TXT, Markdown, CSV · add a **web page or PDF link** · **paste text**. Toggle sources on/off, preview and delete them. Up to 30 sources. |
| 💬 **Chat** | Ask questions across all selected sources. Answers cite the source (and PDF page). If the sources don't contain the answer, it says so. Download the chat. |
| 🎨 **Studio** | Notebook guide (summary + suggested questions), briefing doc, study guide, FAQ, timeline, **mind map** (visual graph), and an **audio overview script** with an optional two-voice **audio** version (beta). Add a "focus" instruction to steer any output. |
| 🧠 **Learn** | Interactive **quiz** (with scoring and explanations) and **flashcards** (flip, next, previous, CSV export). |
| 🔒 **Safety** | Links are fetched only from public websites (private/local addresses are blocked). Source text is treated as data, not instructions. |

## How it works

Gemini Flash has a very large context window, so Notebook AI doesn't need a vector database. It sends your selected sources (up to ~700,000 characters in total, shared fairly between sources) with every request, tagged as `S1, S2, ...`, and asks Gemini to answer only from them and cite what it used.

## Project structure

```
.
├── app.py             # the whole app
├── requirements.txt   # Python dependencies
└── README.md
```

## Run locally

1. Install Python 3.10+.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Get a free Gemini API key at <https://aistudio.google.com/apikey>.
4. Provide the key in **one** of these ways:
   - Paste it in the app's sidebar (easiest), **or**
   - Set an environment variable:
     - macOS/Linux: `export GEMINI_API_KEY="your-key"`
     - Windows (PowerShell): `$env:GEMINI_API_KEY="your-key"`
   - **or** create `.streamlit/secrets.toml` containing:
     ```toml
     GEMINI_API_KEY = "your-key"
     ```
5. Start the app:
   ```bash
   streamlit run app.py
   ```

## Configuration

| Setting | Where | Default |
|---|---|---|
| Gemini API key | Sidebar / `GEMINI_API_KEY` secret / env var | – |
| Model name | Sidebar (button **Find available models** lists valid IDs) | `gemini-2.5-flash` |
| Text-to-speech model | Sidebar → Voice settings | `gemini-2.5-flash-preview-tts` |
| Limits | Constants at the top of `app.py` (`MAX_SOURCES`, `MAX_FILE_BYTES`, `MAX_TOTAL_CHARS`) | 30 sources · 15 MB/file · 700k chars |

Model names must be exact. If you get a "model not found" error, click **Find available models** in the sidebar and pick one from the list. The voice feature uses a preview model, so its name may change; check the list of models for your key in Google AI Studio.

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to <https://share.streamlit.io> and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Choose your repository, branch `main`, and main file path `app.py`.
5. Open **Advanced settings → Secrets** and paste:
   ```toml
   GEMINI_API_KEY = "your-key"
   ```
6. Click **Deploy**.

> ⚠️ Never commit your API key to GitHub. Use Secrets.

## Limitations

- **Scanned / image-only PDFs** can't be read (no OCR). Use a text-based PDF.
- **Web pages that need JavaScript or a login** may return little or no text.
- **YouTube, Google Docs and audio/video files** are not supported (unlike the real NotebookLM).
- Notebooks live in your browser session: refreshing the page clears them. Download chats and outputs you want to keep.
- Audio generation is **beta**: it depends on Google's preview text-to-speech model.
- AI can make mistakes. Check important facts against your original sources.
- Your sources are sent to Google's Gemini API. Don't upload confidential material you aren't allowed to share.

## License

MIT – use it, modify it, share it.
