# 🧠 GoEmotions — Emotion Classifier Web App

A full-featured, multi-page **Streamlit** web application for real-time emotion detection using Google's [GoEmotions](https://ai.googleblog.com/2021/10/goemotions-dataset-for-fine-grained.html) dataset. Classify text, speech, and documents across **27+ fine-grained human emotions** using both classical ML models and a fine-tuned RoBERTa transformer.

---

## 🌟 Live Demo

> Run locally — see [Getting Started](#-getting-started) below.

---

## 📸 Features at a Glance

| Feature | Description |
|---|---|
| 🎯 **Emotion Classifier** | Classify any text into 27+ emotions with confidence scores and top contributing words |
| 🎙️ **Speech to Text** | Record from mic or upload WAV/MP3 → transcribe → classify emotion |
| 🌐 **Translation + TTS** | Translate text across 15+ languages, then read it aloud with gTTS |
| 🔁 **Guided Pipeline** | One-click: Speech → Transcription → Translation → Emotion Classification → TTS |
| 📊 **Emotion Insights Lab** | Batch-analyse many texts, view multi-emotion breakdowns, session mood report |
| 🚨 **Escalation Detector** | Detect emotional escalation in ordered sequences (support tickets, diary entries) |
| 📓 **Emotion Journal** | Persistent personal mood diary backed by SQLite — charts, streaks, PDF report |
| 📈 **Model Evaluation** | Accuracy metrics, confusion matrix, classification report for all trained models |

---

## 🏗️ App Architecture

```
emotion-classifier-web-app-goemotions/
│
├── app.py                      # Main entry point — sidebar navigation
├── multiapp.py                 # Multi-page routing helper
├── model_loader.py             # Resolves which model to load (transformer > sklearn)
├── emotion_explain.py          # TF-IDF contribution explainability helpers
├── emotion_db.py               # SQLite persistence layer for the Emotion Journal
├── transformer_emotion.py      # HuggingFace RoBERTa GoEmotions wrapper
│
├── pages/
│   ├── home.py                 # Landing / home page
│   ├── emotionClassifier.py    # Core text emotion classifier page
│   ├── speech.py               # Speech-to-text (mic + file upload)
│   ├── text.py                 # Translation + Text-to-Speech
│   ├── guided_pipeline.py      # One-click end-to-end pipeline
│   ├── insights.py             # Batch analytics + Escalation Detector
│   ├── journal.py              # Emotion Journal (3-tab mood diary)
│   ├── model_evaluation.py     # Model metrics & evaluation dashboard
│   └── workspace.py            # Unified tabbed workspace (all pages in one)
│
├── models/                     # Trained sklearn model .pkl files
│   ├── emotion_classifier_goemotions_tfidf_lr.pkl
│   ├── emotion_classifier_goemotions_improved.pkl
│   ├── emotion_classifier_goemotions_ensemble.pkl
│   └── ...
│
├── scripts/                    # Training scripts
│   └── train_goemotions_improved.py
│
├── data/                       # Auto-created at runtime
│   └── emotion_journal.db      # SQLite journal database (local, not committed)
│
└── requirements.txt
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or higher
- pip

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/emotion-classifier-web-app-goemotions.git
cd emotion-classifier-web-app-goemotions
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The bundled MiniLM model runs locally once dependencies are installed.

### 4. Run the app

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 🤖 Models

The default is a fine-tuned MiniLM blended with the word and character TF-IDF logistic regression member of the existing ensemble. The bundled checkpoint requires no model download. The original RoBERTa checkpoint and sklearn models remain available as fallbacks.

| Single-label GoEmotions test (4,590 comments) | Accuracy | Macro-F1 | Weighted F1 |
|---|---:|---:|---:|
| Fine-tuned MiniLM + TF-IDF logistic regression | 63.01% | 52.32% | 62.30% |
| RoBERTa (previously recorded) | 61.79% | 50.69% | 61.12% |
| Original soft-voting ensemble (reproduced) | 58.61% | 45.70% | 56.69% |

MiniLM + TF-IDF achieved 55.50% macro precision and 53.05% macro recall. It achieved **87.02% top-3 accuracy** (3,994 of 4,590 test labels appeared among the three suggestions). With the confidence cutoff selected on dev for at least 82% accepted accuracy, **81.63% of accepted test predictions were correct**, at **43.88% coverage** (2,014 accepted and 2,576 withheld). The benchmark's all-comment top-1 accuracy remains 63.01%. The [full report](models/goemotions_minilm_metrics.json) includes dev and test precision, recall, F1 and class supports. The [28-class test confusion matrix](models/goemotions_minilm_confusion.csv) contains raw counts. Training retained all 43,410 official train examples and their original annotations. Checkpoint, class offsets and blend were selected on the 4,548 single-label dev examples. The test split was scored after selection.

```bash
python scripts/benchmark_goemotions.py --split test --min-dev-accuracy 0.82 --confusion-csv models/goemotions_minilm_confusion.csv
python scripts/benchmark_goemotions.py --split dev
python scripts/train_minilm_goemotions.py --output models/goemotions-minilm
```

The training command needs the pinned public MiniLM base checkpoint. Pass `--offline` if the checkpoint is already cached. Use a trusted repository copy when loading the bundled sklearn pickle files. The reported results were reproduced with PyTorch 2.14.0, Transformers 5.17.0 and scikit-learn 1.7.2.

---

## 📓 Feature Deep-Dives

### Emotion Journal

A persistent SQLite-backed mood diary. Every classification made anywhere in the app is **automatically saved** to a local database.

**Three tabs:**
- **✍️ Write & Classify** — Type a journal entry, get instant emotion classification + top-5 chart, auto-saved to DB
- **📅 My Mood History** — Timeline chart, emotion donut chart, 🔥 streak counter, delete entries, CSV export
- **📋 Mood Report** — Positive/Negative/Neutral polarity breakdown, auto-generated summary paragraph, PDF download

The database lives at `data/emotion_journal.db` and persists across app restarts.

---

### 🚨 Escalation Detector

Analyses an **ordered sequence** of texts and detects whether negative emotions are increasing over time. Ideal for support tickets, HR feedback, chat logs, or diary entries.

**How it works:**
1. Each text is classified → probability vector extracted
2. A **negativity score** (0–1) is computed = sum of probabilities for `anger, fear, sadness, disgust, grief, annoyance, remorse` etc.
3. Scores are compared consecutively → trend arrows (↑ ↓ →)
4. Rolling slope + peak score → **4-level alert**:

| Alert | Condition |
|---|---|
| 🔴 Critical | Consistently rising scores, final score > 0.60 |
| 🟠 Warning | Upward trend detected, final score > 0.40 |
| 🟡 Watch | Elevated but not escalating |
| 🟢 Stable | No significant escalation |

**Outputs:** Alert badge, 4 metrics, entry-by-entry table with coloured rows, negativity drift line chart with threshold lines, stacked emotion-category area chart, CSV export.

---

### 🎙️ Speech to Text

- Record directly from your **microphone** using `SpeechRecognition`
- Or upload a **WAV / MP3** file
- Auto-transcribes and optionally sends the text to the classifier

---

### 🌐 Translation + TTS

- Translate between 15+ languages using `deep-translator` (MyMemory primary, Google fallback)
- Synthesise the translated text to speech using `gTTS`
- Download the audio file

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| **UI Framework** | [Streamlit](https://streamlit.io/) |
| **ML — Transformer** | [Hugging Face Transformers](https://huggingface.co/), local GoEmotions MiniLM, optional RoBERTa |
| **ML — Classical** | scikit-learn (TF-IDF, LogisticRegression, LinearSVC, VotingClassifier) |
| **Data** | pandas, numpy |
| **Charts** | Altair, Plotly |
| **Speech** | SpeechRecognition, gTTS |
| **Translation** | deep-translator (MyMemory + Google) |
| **Database** | SQLite3 (built-in Python) |
| **PDF Export** | fpdf2 |
| **Dataset** | [Google GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions) |

---

## 📊 Emotions Supported

The app classifies text into the full **28 GoEmotions classes**:

```
admiration · amusement · anger · annoyance · approval · caring · confusion
curiosity · desire · disappointment · disapproval · disgust · embarrassment
excitement · fear · gratitude · grief · joy · love · nervousness · neutral
optimism · pride · realization · relief · remorse · sadness · surprise
```

---

## 📁 Key Files Reference

| File | Purpose |
|---|---|
| [`app.py`](app.py) | App entry point, sidebar navigation |
| [`emotion_db.py`](emotion_db.py) | SQLite CRUD for Emotion Journal |
| [`model_loader.py`](model_loader.py) | Smart model resolution (transformer → sklearn fallback chain) |
| [`emotion_explain.py`](emotion_explain.py) | TF-IDF word contribution explainability |
| [`pages/journal.py`](pages/journal.py) | 3-tab persistent Emotion Journal |
| [`pages/insights.py`](pages/insights.py) | Batch analytics + Escalation Detector |
| [`pages/guided_pipeline.py`](pages/guided_pipeline.py) | End-to-end Speech → Emotion pipeline |
| [`requirements.txt`](requirements.txt) | All Python dependencies |

---

## 🗺️ Roadmap

- [x] Text emotion classifier (sklearn + transformer)
- [x] Speech-to-text integration
- [x] Translation + TTS
- [x] Guided one-click pipeline
- [x] Batch insights & analytics
- [x] Emotion Journal (SQLite persistence)
- [x] Escalation Detector
- [ ] Face / webcam emotion detection (DeepFace)
- [ ] Multilingual model (XLM-RoBERTa) — no translation needed
- [ ] REST API (FastAPI wrapper)
- [ ] HuggingFace Spaces deployment

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you'd like to change.

1. Fork the repo
2. Create your feature branch: `git checkout -b feature/my-new-feature`
3. Commit your changes: `git commit -m 'Add some feature'`
4. Push to the branch: `git push origin feature/my-new-feature`
5. Open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

- [Google Research — GoEmotions Dataset](https://github.com/google-research/google-research/tree/master/goemotions)
- [SamLowe/roberta-base-go_emotions](https://huggingface.co/SamLowe/roberta-base-go_emotions) on HuggingFace
- [Streamlit](https://streamlit.io/) for the UI framework
- [deep-translator](https://github.com/nidhaloff/deep-translator) for translation support

---

<p align="center">Built with ❤️ using Python + Streamlit + GoEmotions</p>
