from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import sqlite3
import os
from werkzeug.utils import secure_filename
import smtplib
from email.message import EmailMessage

# ---------- CHATBOT IMPORTS ----------
import json
import random
import pickle
import nltk
import numpy as np
from nltk.stem.lancaster import LancasterStemmer
from tensorflow.keras.models import load_model

nltk.download("punkt")
stemmer = LancasterStemmer()

app = Flask(__name__)
app.secret_key = "secretkey123"

# ==========================================================
# ===================== BASE DIRECTORY =====================
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SAMPLE_JSON_PATH = os.path.join(BASE_DIR, "sample.json")
PICKLE_PATH = os.path.join(BASE_DIR, "assets", "input_data.pickle")
MODEL_PATH = os.path.join(BASE_DIR, "assets", "chatbot.keras")

# ==========================================================
# ===================== DATABASE ===========================
# ==========================================================

def get_db():
    conn = sqlite3.connect(os.path.join(BASE_DIR, "users.db"))
    conn.row_factory = sqlite3.Row
    return conn

def create_table():
    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT,
            user_type TEXT,
            email TEXT,
            phone TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS recruit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_title TEXT,
            job_description TEXT,
            education TEXT,
            skills TEXT
        )
    """)

    conn.commit()
    conn.close()

create_table()

# ==========================================================
# ===================== CHATBOT SETUP ======================
# ==========================================================

with open(SAMPLE_JSON_PATH, "r", encoding="utf-8") as f:
    intents = json.load(f)

with open(PICKLE_PATH, "rb") as f:
    words, labels, training, output = pickle.load(f)

chatbot_model = load_model(MODEL_PATH)

def bag_of_words(sentence):
    bag = [0] * len(words)
    sentence_words = nltk.word_tokenize(sentence)
    sentence_words = [stemmer.stem(w.lower()) for w in sentence_words]

    for sw in sentence_words:
        for i, w in enumerate(words):
            if w == sw:
                bag[i] = 1

    return np.array(bag)

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_input = data.get("message", "")

    bow = bag_of_words(user_input)
    results = chatbot_model.predict(np.array([bow]), verbose=0)[0]
    idx = np.argmax(results)

    if results[idx] < 0.8:
        return jsonify({"reply": "Sorry, I didn’t understand that. Please try again."})

    tag = labels[idx]
    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return jsonify({"reply": random.choice(intent["responses"])})

    return jsonify({"reply": "Sorry, something went wrong."})

# ==========================================================
# ===================== ROUTES =============================
# ==========================================================

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        conn = get_db()
        try:
            conn.execute(
                "INSERT INTO users (username, password, user_type, email, phone) VALUES (?,?,?,?,?)",
                (
                    request.form["username"],
                    request.form["password"],
                    request.form["user_type"],
                    request.form["email"],
                    request.form["phone"]
                )
            )
            conn.commit()
            return redirect(url_for("login"))
        except:
            return "Username already exists!"
        finally:
            conn.close()

    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        conn = get_db()
        user = conn.execute(
            "SELECT * FROM users WHERE username=? AND password=?",
            (request.form["username"], request.form["password"])
        ).fetchone()
        conn.close()

        if user:
            session["user"] = user["username"]

            if user["user_type"].lower() == "student":
                return render_template("Studenthome.html", user=user["username"])
            elif user["user_type"].lower() == "hr":
                return render_template("HRhome.html", user=user["username"])
            else:
                return render_template("POHome.html", user=user["username"])

        return "Invalid login"

    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

# ==========================================================
# ===================== RESUME UPLOAD ======================
# ==========================================================

BASE_RESUME_PATH = os.path.join(BASE_DIR, "Resumes")

@app.route("/upload_resume", methods=["GET", "POST"])
def upload_resume():
    if "user" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":
        file = request.files.get("resume")

        if not file or not file.filename.endswith(".pdf"):
            return "Only PDF files allowed"

        user_folder = os.path.join(BASE_RESUME_PATH, session["user"])
        os.makedirs(user_folder, exist_ok=True)

        file.save(os.path.join(user_folder, secure_filename(file.filename)))
        return render_template("upload_success.html", user=session["user"])

    return render_template("upload.html", user=session["user"])

# ==========================================================
# ===================== SCHEDULE INTERVIEW ================
# ==========================================================

@app.route("/schedule_interview", methods=["GET", "POST"])
def schedule_interview():
    if "user" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":
        conn = get_db()
        students = conn.execute(
            "SELECT username, email FROM users WHERE user_type='student'"
        ).fetchall()
        conn.close()

        for student in students:
            msg = EmailMessage()
            msg["Subject"] = "Interview Scheduled"
            msg["From"] = "eshruthipreetham@gmail.com"
            msg["To"] = student["email"]

            msg.set_content(f"""
Hello {student['username']},

Company: {request.form['company']}
Post: {request.form['job_title']}
Date: {request.form['date']}
Qualification: {request.form['qualification']}
Vacancy: {request.form['vacancy']}

Regards,
Placement Office
""")

            with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
                server.login("eshruthipreetham@gmail.com", "gecankmvlarudktb")
                server.send_message(msg)

        return redirect(url_for("schedule_success"))

    return render_template("schedule_interview.html")

@app.route("/schedule_success")
def schedule_success():
    return render_template("schedule_success.html")

# ==========================================================
# =================== HR RECRUITMENT =======================
# ==========================================================

@app.route("/add_recruitment", methods=["GET", "POST"])
def add_recruitment():
    if "user" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":
        job_title = request.form["job_title"]
        job_description = request.form["job_description"]
        education = request.form["education"]
        skills = request.form["skills"]

        conn = get_db()
        conn.execute("""
            INSERT INTO recruit (job_title, job_description, education, skills)
            VALUES (?, ?, ?, ?)
        """, (job_title, job_description, education, skills))
        conn.commit()
        conn.close()

        return redirect(url_for("view_recruitment"))

    return render_template("recruitment.html")


@app.route("/view_recruitment")
def view_recruitment():
    if "user" not in session:
        return redirect(url_for("login"))

    conn = get_db()
    data = conn.execute("SELECT * FROM recruit").fetchall()
    conn.close()

    return render_template("view_recruitment.html", data=data)

# ==========================================================
# ===================== RUN APP ============================
# ==========================================================

if __name__ == "__main__":
    app.run(debug=True)