# CampusMate AI

CampusMate AI is a local-first Streamlit college companion. It uses Firebase Authentication and Firestore for accounts and user-owned records, Ollama for local inference, and ChromaDB for document retrieval.

## Current working features

- Google and email/password sign-in through Firebase Authentication.
- User-specific Firestore chat history.
- Dashboard with real saved academic totals and upcoming deadlines.
- Academic record management for subjects, timetable, attendance, assignments, examinations, and calendar events.
- Create, edit, and delete operations for academic records.
- Attendance percentages calculated from the student's recorded attended and conducted class counts.
- PDF, TXT, and DOCX text extraction, chunking, Ollama embeddings, and ChromaDB retrieval.
- Per-user vector collections and owner-filtered document retrieval.
- Per-document indexing, duplicate detection, and document deletion.
- Ollama generation using configurable local models.

Academic and campus information is not pre-filled. Students enter their own information; the application does not present it as an official college schedule or record.

## Architecture

```text
Streamlit UI (app.py)
├── backend/academic.py          Firestore academic records and UI
├── backend/dashboard.py         User-specific dashboard
├── backend/document_processing.py PDF/TXT/DOCX extraction
├── backend/rag.py               Per-user ChromaDB and retrieval helpers
├── Firebase Authentication      Sign-in and session
├── Firestore                    User profile, chats, academic records
├── ChromaDB                     Local, per-user document vectors
└── Ollama                       Local chat and embedding models
```

## Local setup (Windows PowerShell)

1. Install Python and [Ollama](https://ollama.com/).
2. Create and activate a virtual environment:

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

3. Pull the local models:

   ```powershell
   ollama pull qwen3:4b
   ollama pull nomic-embed-text:latest
   ```

4. Configure Firebase:
   - Add the Firebase web configuration under `[firebase]` in `.streamlit/secrets.toml`.
   - Enable Google sign-in in Firebase Authentication.
   - Add `localhost` and `127.0.0.1` to Authentication's authorized domains for local use.
   - Give the server a Firebase Admin service-account credential through `GOOGLE_APPLICATION_CREDENTIALS`, or configure `firebase_service_account` in Streamlit secrets.
   - Keep service-account credentials and `secrets.toml` out of source control. `.gitignore` excludes the local credential files and data stores.

5. Start Ollama and run the app:

   ```powershell
   ollama serve
   $env:GOOGLE_APPLICATION_CREDENTIALS = "C:\secure\firebase-service-account.json"
   python -m streamlit run app.py
   ```

   Open `http://localhost:8501`. The app also supports `http://127.0.0.1:8501` when that host is authorized in Firebase.

The local model settings can be overridden with `OLLAMA_HOST`, `OLLAMA_CHAT_MODEL`, and `OLLAMA_EMBEDDING_MODEL`. `.env.example` lists these variables; export them in the shell or hosting environment because the app does not load `.env` files automatically.

## Firestore access rules

`firestore.rules` restricts user records to their owner and limits announcement management to Firebase users with the `admin` custom claim. Review and publish these rules in the Firebase Console before production use. The application uses the Firebase Admin SDK on the server, which bypasses Firestore rules; server-side code must continue to scope all queries and writes to the authenticated user.

## Verification

Run the focused automated tests with:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests cover academic validation and attendance calculations, user-scoped Firestore paths, document extraction, and ChromaDB owner-filtered retrieval.

## Not implemented yet
Optional future enhancements include AI quiz generation and scoring, flashcards, announcements, richer notifications, and production deployment automation. Demo data and external setup requirements are clearly identified in the application.
