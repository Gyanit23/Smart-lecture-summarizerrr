# Smart Lecture Summarizer — AI-Powered NLP Platform

Upload a lecture recording (or paste text) → **speech-to-text** (Whisper) → **NLP summary** + **auto-generated
questions** → everything stored in **MySQL** and served through **REST APIs** with a web UI.
A **benchmark suite** compares outputs against expected results across varied audio inputs.

| Resume claim | Where it lives |
|---|---|
| NLP + speech-to-text | `app/services/stt.py` (faster-whisper), `nlp_utils.py` |
| Automated summarization | `app/services/summarizer.py` (TF-IDF + TextRank + position prior) |
| Question generation | `app/services/question_generator.py` (definition, fill-in-the-blank, reason, explain) |
| **AI/ML**: trained sentence ranker (LogReg, leave-one-lecture-out CV vs baselines) | `benchmark/train_ranker.py`, features in `summarizer.py` |
| **AI/ML**: Whisper tiny/base/small comparison (WER vs speed, per accent) | `benchmark/compare_whisper.py` |
| **GenAI**: abstractive summary + MCQs | `app/services/genai.py`, provider-agnostic client `llm.py` (Ollama / Gemini / Claude) |
| **RAG chat** with faithfulness check | `app/services/rag.py`, endpoint `/api/lectures/<id>/chat` |
| Benchmarking vs expected results, varied audio | `benchmark/` (WER, ROUGE-1/2/L, keyword recall, question coverage; 4 lectures x 4 accents/speeds) |
| RESTful APIs | `app/routes.py` |
| MySQL storage & retrieval | `app/models.py` (lectures, questions, benchmarks), `schema.sql` |

## 1. Setup (VS Code)

Requirements: **Python 3.10 - 3.12**, **MySQL 8** running locally (or Docker).

```bash
# open the folder in VS Code (File > Open Folder), then open the terminal (Ctrl + `)
python -m venv venv

# activate:  Windows ->  venv\Scripts\activate      Mac/Linux ->  source venv/bin/activate

pip install -r requirements.txt
```
(In VS Code press `Ctrl+Shift+P` > "Python: Select Interpreter" > pick the `venv` one.)

### MySQL
Pick ONE: installed MySQL Server / XAMPP, or Docker: `docker compose up -d` (user `root`, password `root123`).

```bash
copy .env.example .env        # Windows      |   cp .env.example .env     # Mac/Linux
```
Edit `.env` and set `DB_PASSWORD` (and host/port/user if different). The app **creates the database and
tables automatically** on first start (`schema.sql` is only for manual setup).

## 2. Run
```bash
python run.py
```
Open http://127.0.0.1:5000. The first audio upload downloads the Whisper `base` model (~150 MB, one time).
Change `WHISPER_MODEL` in `.env` (`tiny` = fastest, `small` = more accurate).

## 3. Tests
```bash
pytest
```
(Uses a temporary SQLite DB, so MySQL is not needed for tests.)

## 4. Benchmarks
```bash
python -m benchmark.run_benchmark --mode text          # quick, offline, no audio needed
python -m benchmark.generate_samples                   # creates varied audio (needs internet, uses gTTS)
python -m benchmark.run_benchmark --mode audio         # full pipeline: audio -> text -> summary -> questions
```
Expected transcripts / summaries / keywords: `benchmark/samples.json`. Output: table in terminal, CSV in
`benchmark/results/`, rows in MySQL table `benchmarks` (also visible in the UI "Benchmarks" tab).
Lower **WER** is better; higher ROUGE / recall / coverage / validity is better.

## 5. AI/ML experiments

```bash
python -m benchmark.train_ranker                      # trains + cross-validates a sentence-importance model
python -m benchmark.compare_whisper --models tiny base   # needs audio from generate_samples (+ internet for model download)
```
* **train_ranker**: scikit-learn LogisticRegression on 4 sentence features (TextRank, TF-IDF, position, length),
  labelled from the reference summaries. Leave-one-lecture-out cross-validation against the hand-tuned heuristic
  and a lead-k baseline. On the bundled 4 lectures the learned model does **not** beat the heuristic
  (ROUGE-1 about 0.33 vs 0.39), which is expected with so little data; add more lectures to `samples.json` and
  re-run. Use the saved model with `SUMMARIZER=learned` in `.env` (default stays `heuristic`).
* **compare_whisper**: WER, time and real-time speed for each Whisper size, plus WER per accent/speed variant.

## 6. GenAI setup (optional, works alongside the offline NLP)

Without any setup the app runs fully offline (extractive NLP + TF-IDF retrieval). To switch GenAI on, pick ONE
provider in `.env`:

| Provider | Cost | `.env` |
|---|---|---|
| **Ollama** | free, runs on your laptop | install from ollama.com, run `ollama pull llama3.2`, then `LLM_PROVIDER=ollama` |
| **Gemini** | free tier | key from aistudio.google.com/apikey -> `LLM_PROVIDER=gemini`, `GEMINI_API_KEY=...` |
| **Claude** | paid | key from console.anthropic.com -> `LLM_PROVIDER=claude`, `ANTHROPIC_API_KEY=...` |

Restart `python run.py`. In the UI choose **Method: GenAI** when creating/regenerating a lecture, and use the
**Ask AI** tab on any lecture.

* **Abstractive summary + MCQs** (`mode=llm`): the LLM rewrites the summary and creates multiple-choice and
  short-answer questions. If the LLM fails, the app falls back to the offline method and tells you in `warnings`.
* **RAG chat**: the transcript is split into chunks, the best chunks for your question are retrieved
  (cosine similarity), and the LLM must answer **only from those chunks** and cite them `[1]`, `[2]`.
  Unanswerable questions return "I couldn't find this in the lecture." Without an LLM, you get the best matching
  sentences instead.
* **Faithfulness score**: share of answer sentences supported by the retrieved text (hallucination check).
* Better retrieval (optional, big download): `pip install -r requirements-genai.txt` enables MiniLM sentence
  embeddings; otherwise TF-IDF is used (`EMBEDDINGS=tfidf` forces it).
* With an LLM configured, the benchmark also compares **extractive vs GenAI** (variant `llm`) and scores the RAG
  chat (retrieval hit, answer recall, faithfulness). Results go to MySQL tables `benchmarks` and `rag_benchmarks`.

## 7. REST API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | service + DB check |
| POST | `/api/lectures` | multipart `audio` **or** JSON/form `text`; optional `title`, `summary_ratio` (0.1-0.7), `num_questions` (1-20), `mode` (`extractive` or `llm`) |
| GET | `/api/lectures?q=&page=&per_page=` | list / search / paginate |
| GET | `/api/lectures/<id>` | full lecture (transcript, summary, questions) |
| PUT/PATCH | `/api/lectures/<id>` | rename (`title`) |
| DELETE | `/api/lectures/<id>` | delete lecture, questions and audio file |
| POST | `/api/lectures/<id>/regenerate` | new summary/questions with other settings |
| GET | `/api/lectures/<id>/questions` | questions only |
| GET | `/api/lectures/<id>/export` | download `.txt` |
| POST | `/api/benchmarks/run` | `{"mode": "text" or "audio"}` |
| POST | `/api/lectures/<id>/chat` | RAG question `{"question": "..."}` -> answer, sources, faithfulness |
| GET/DELETE | `/api/lectures/<id>/chat` | chat history / clear |
| GET | `/api/llm/status` | which provider/model is active |
| GET | `/api/benchmarks` | stored results + averages |

```bash
curl -X POST http://127.0.0.1:5000/api/lectures -F "audio=@lecture.mp3" -F "title=OS Lecture" -F "num_questions=6"
```

## Troubleshooting
* **`Could not connect to MySQL`** - MySQL not running, or wrong values in `.env`.
* **`pip install` fails for faster-whisper** - use Python 3.10-3.12 and `python -m pip install --upgrade pip`.
* **Audio takes long** - CPU transcription; use `WHISPER_MODEL=tiny` or shorter clips.
* **Already ran the old version?** New tables are created automatically; nothing to migrate.
* Summaries in `extractive` mode are *extractive* (best sentences are selected) and questions are rule-based, so everything
  works offline without paid APIs.
