# 🧭 AI Assessment, Career & Video Search Workbench

A modular, multi-page Streamlit web application combining:
1. **Open-Ended Response Grader & Micro-Tutor** (`pages/1_Open_Ended_Grader.py`) — Held-out instructor rubrics and boundary examples (Score 0/1/2), concise holistic grading, inline span-bound feedback highlights, and confusion-triggered analogies/worked examples.
2. **Resume Analyzer, Job Match & AI Interview Coach** (`pages/2_Resume_and_Interview_Coach.py`) — Bulk `.pdf` (`pdfplumber`) and `.docx` (`python-docx`) parsing with `spaCy` NER + Regex, one-click `.xlsx` export (`openpyxl`), 10-dimension rubric scoring (`0–100`), weighted JD skill-gap analysis with evidence-cited reports, and tailored Technical / Gap-Awareness / STAR Behavioral interview prep.
3. **Video Semantic Search & Tutorial Finder** (`pages/3_Video_Semantic_Search.py`) — Timestamped JSON/SRT/VTT/plain-text transcript indexing, YouTube metadata support, configurable segment chunking, local TF-IDF or neural embeddings (OpenAI/Ollama), hybrid vector + BM25 search with optional LLM reranking, and direct timestamp jump links.

---

## 📁 Project Structure

```text
├── app.py                                   # Main Streamlit entry point & live metrics
├── pages/
│   ├── 1_Open_Ended_Grader.py               # Educational Assessment & Micro-Tutor
│   ├── 2_Resume_and_Interview_Coach.py      # Resume Parser, Job Match & Interview Prep
│   └── 3_Video_Semantic_Search.py           # Video Semantic Search & Tutorial Finder
├── utils/
│   ├── __init__.py
│   ├── llm_client.py                        # Model-agnostic wrapper (OpenAI / Groq / Ollama)
│   ├── grader.py                            # Held-out grading, span highlighting & analogies
│   ├── resume_parser.py                     # PDF/DOCX extraction, spaCy NER, 10-dim rubric, Excel
│   ├── video_search.py                      # Transcript chunking, embeddings & hybrid search
│   └── ui_helpers.py                        # Shared sidebar config & session state helpers
├── tests/
│   ├── test_grader.py
│   ├── test_llm_client.py
│   ├── test_resume_parser.py
│   ├── test_streamlit_pages.py
│   └── test_video_search.py
├── .streamlit/
│   └── config.toml                          # Streamlit theme & upload configuration
├── .env.example                             # Template for local environment variables
├── .gitignore
├── requirements.txt                         # Pinned dependencies incl. en-core-web-sm
└── README.md
```

---

## 🚀 Local Setup & Verification

1. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

2. **Install pinned dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   *(Optional fallback if your environment restricts direct GitHub wheel URLs in `requirements.txt`: run `python -m spacy download en_core_web_sm`.)*

3. **Configure environment variables (optional for live LLM calls)**
   ```bash
   cp .env.example .env
   ```
   Fill in `OPENAI_API_KEY`, `GROQ_API_KEY`, or start local Ollama (`ollama serve`) and pull a model (e.g., `ollama pull llama3.2`).

4. **Run the unit & Streamlit page test suite**
   ```bash
   pytest -v
   ```

5. **Start the application locally**
   ```bash
   streamlit run app.py
   ```

---

## ☁️ Deploying to Streamlit Community Cloud

1. **Push your repository to GitHub**
   ```bash
   git init
   git add .
   git commit -m "Initial commit: AI Assessment, Career & Video Search Workbench"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
   > **Note:** Verify `.gitignore` excludes `.env` and `.streamlit/secrets.toml` so no API keys are committed.

2. **Connect the GitHub repo to Streamlit Community Cloud**
   - Sign in at [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
   - Click **Create app** → **Yup, I have an app**.
   - Select your repository, branch (`main`), and main file path (`app.py`).
   - *(Optional)* Under **Advanced settings**, choose Python 3.11+ if available.

3. **Configure `st.secrets` in Streamlit Community Cloud**
   - In your deployed app dashboard, open **Settings → Secrets**.
   - Paste your TOML secrets (only add the providers you plan to use):
     ```toml
     OPENAI_API_KEY = "sk-..."
     GROQ_API_KEY = "gsk_..."
     DEFAULT_LLM_PROVIDER = "OpenAI"
     ```
   - Save secrets and reboot/redeploy the app.

4. **Verify all three pages**
   - **Open-Ended Grader:** Test Instructor Setup vs. Student View and submit an answer with *Request Hint / Clarify Confusion*.
   - **Resume & Interview Coach:** Upload `.pdf`/`.docx` resumes (or load samples), download the `.xlsx` report, inspect the 10-dimension chart, run Job Match, and generate STAR questions.
   - **Video Semantic Search:** Load sample tutorials or upload a JSON/SRT transcript, then run a natural language query and click **Jump to Timestamp**.
