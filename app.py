import os
import uuid
import sqlite3
import pandas as pd

from flask import Flask, render_template, request, redirect, url_for, flash
from dotenv import load_dotenv
from pypdf import PdfReader

import chromadb
from chromadb.utils.embedding_functions import (
    SentenceTransformerEmbeddingFunction
)

from google import genai

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "change-this-secret")

UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {".csv", ".pdf", ".txt"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

# ---------------- DATABASE ----------------

def get_db():
    db = sqlite3.connect("database.db")
    db.row_factory = sqlite3.Row
    return db

def init_db():
    db = get_db()

    db.execute("""
    CREATE TABLE IF NOT EXISTS records (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id TEXT,
        date TEXT,
        attendance TEXT,
        work_log TEXT,
        supervisor_note TEXT,
        approval_status TEXT,
        source TEXT
    )
    """)

    db.execute("CREATE INDEX IF NOT EXISTS idx_records_student_date "
               "ON records (student_id, date)")
    db.execute("CREATE INDEX IF NOT EXISTS idx_records_approval "
               "ON records (approval_status)")

    db.commit()
    db.close()

# ---------------- RAG DATABASE ----------------

embedding_function = SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="internship_documents",
    embedding_function=embedding_function
)

def add_to_rag(text):
    if not text or not text.strip():
        return
    collection.add(
        ids=[str(uuid.uuid4())],
        documents=[text]
    )

def retrieve_documents(question):
    count = collection.count()
    if count == 0:
        return []

    result = collection.query(
        query_texts=[question],
        n_results=min(4, count)
    )

    return result["documents"][0] if result["documents"] else []

# ---------------- DOCUMENT UPLOAD ----------------

def allowed_file(filename):
    return os.path.splitext(filename.lower())[1] in ALLOWED_EXTENSIONS

def extract_text(path):
    if path.lower().endswith(".pdf"):
        reader = PdfReader(path)
        return "\n".join(
            page.extract_text() or "" for page in reader.pages
        )

    if path.lower().endswith(".txt"):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    return ""

REQUIRED_CSV_COLUMNS = {
    "student_id", "date", "attendance",
    "work_log", "supervisor_note", "approval_status"
}

def save_csv(path):
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise ValueError(f"Could not read CSV: {e}")

    if not REQUIRED_CSV_COLUMNS.issubset(df.columns):
        missing = REQUIRED_CSV_COLUMNS - set(df.columns)
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    db = get_db()
    inserted = 0

    try:
        for _, row in df.iterrows():
            values = {
                key: "" if pd.isna(row[key]) else str(row[key]).strip()
                for key in REQUIRED_CSV_COLUMNS
            }

            db.execute("""
            INSERT INTO records
            (student_id, date, attendance, work_log,
             supervisor_note, approval_status, source)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                values["student_id"],
                values["date"],
                values["attendance"],
                values["work_log"],
                values["supervisor_note"],
                values["approval_status"],
                os.path.basename(path)
            ))
            inserted += 1

            add_to_rag(
                f"Student: {values['student_id']}. "
                f"Date: {values['date']}. "
                f"Attendance: {values['attendance']}. "
                f"Work: {values['work_log']}. "
                f"Supervisor note: {values['supervisor_note']}. "
                f"Approval: {values['approval_status']}."
            )

        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

    return inserted

# ---------------- VERIFICATION TOOLS ----------------

def find_duplicates():
    db = get_db()
    rows = db.execute("""
    SELECT student_id, date, COUNT(*) AS total
    FROM records
    GROUP BY student_id, date
    HAVING COUNT(*) > 1
    """).fetchall()
    db.close()
    return [dict(row) for row in rows]

def find_missing_approvals():
    db = get_db()
    rows = db.execute("""
    SELECT * FROM records
    WHERE approval_status IS NULL
       OR TRIM(approval_status) = ''
       OR LOWER(TRIM(approval_status)) IN ('pending', 'missing')
    """).fetchall()
    db.close()
    return [dict(row) for row in rows]

def find_missing_notes():
    db = get_db()
    rows = db.execute("""
    SELECT * FROM records
    WHERE LOWER(TRIM(attendance)) = 'present'
      AND (
        supervisor_note IS NULL
        OR TRIM(supervisor_note) = ''
      )
    """).fetchall()
    db.close()
    return [dict(row) for row in rows]

def get_summary():
    db = get_db()
    total = db.execute("SELECT COUNT(*) FROM records").fetchone()[0]
    students = db.execute(
        "SELECT COUNT(DISTINCT student_id) FROM records"
    ).fetchone()[0]
    db.close()

    return {
        "total": total,
        "students": students,
        "duplicates": len(find_duplicates()),
        "pending": len(find_missing_approvals()),
        "missing_notes": len(find_missing_notes())
    }

# ---------------- AI AGENT ----------------

def run_agent(question):
    q = question.lower()

    if "duplicate" in q:
        result = find_duplicates()
        return "Duplicate attendance records:\n" + str(result)

    if "approval" in q or "approved" in q:
        result = find_missing_approvals()
        return "Pending or missing approvals:\n" + str(result)

    if "supervisor" in q or "feedback" in q:
        result = find_missing_notes()
        return "Missing supervisor notes:\n" + str(result)

    if "summary" in q or "overview" in q:
        return "Internship summary:\n" + str(get_summary())

    documents = retrieve_documents(question)

    if not documents:
        return "No matching internship documents found."

    context = "\n".join(documents)

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        return (
            "Relevant retrieved records:\n" + context +
            "\n\nAdd GEMINI_API_KEY to enable AI-generated answers."
        )

    try:
        client_ai = genai.Client(api_key=api_key)
        response = client_ai.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"""
You are InternGuard AI, an internship verification assistant.

Answer using only the retrieved information below.
If information is missing, say that it is unavailable.
Do not invent student records or approvals.

Retrieved information:
{context}

User question:
{question}
"""
        )
        return response.text

    except Exception as e:
        app.logger.exception("Gemini API error: %s", e)
        return "AI service unavailable. Retrieved records:\n" + context

# ---------------- FLASK ROUTES ----------------

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":

        if "file" in request.files:
            file = request.files["file"]

            if not file or not file.filename:
                flash("No file selected.")
                return redirect(url_for("index"))

            filename = os.path.basename(file.filename)

            if not allowed_file(filename):
                flash("Upload CSV, PDF or TXT only.")
                return redirect(url_for("index"))

            safe_name = f"{uuid.uuid4().hex}_{filename}"
            path = os.path.join(UPLOAD_FOLDER, safe_name)
            file.save(path)

            try:
                if filename.lower().endswith(".csv"):
                    count = save_csv(path)
                    flash(f"CSV uploaded — {count} record(s) imported.")
                else:
                    text = extract_text(path)
                    if not text.strip():
                        raise ValueError("No readable text found")
                    add_to_rag(text)
                    flash("Document uploaded successfully!")

            except Exception as e:
                app.logger.exception("Upload error")
                flash(f"Upload error: {e}")

            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass

            return redirect(url_for("index"))

        question = request.form.get("question", "").strip()

        if question:
            answer = run_agent(question)
            return render_template(
                "index.html",
                summary=get_summary(),
                answer=answer,
                question=question
            )

    return render_template(
        "index.html",
        summary=get_summary(),
        answer=None,
        question=None
    )

@app.route("/verify")
def verify():
    return {
        "duplicates": find_duplicates(),
        "pending_approvals": find_missing_approvals(),
        "missing_notes": find_missing_notes(),
        "summary": get_summary()
    }

@app.errorhandler(413)
def too_large(e):
    flash("File is too large (max 10 MB).")
    return redirect(url_for("index"))

# ---------------- ENTRY POINT ----------------

init_db()

if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG", "false").lower() == "true")