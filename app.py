# app.py
from flask import Flask, request, jsonify, render_template, session,redirect, url_for, flash
from pymongo import MongoClient
import os
from dotenv import load_dotenv
from datetime import datetime
from collections import Counter
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps

# -------- App & env --------
app = Flask(__name__)
load_dotenv()
app.secret_key = os.getenv("FLASK_SECRET_KEY", "please_set_a_real_secret")

# -------- MongoDB Setup --------
MONGO_URI: str = os.getenv("MONGO_URI")
DB_NAME: str = os.getenv("DB_NAME")

client = MongoClient(MONGO_URI, tls=True, tlsAllowInvalidCertificates=True)
db = client[DB_NAME]
employees_col = db["employees"]
drift_col = db["skill_drift_results"]
users_col = db["users"]  # new collection for authentication



# ------------------- Load Skills Dataset -------------------
DATASET_PATH = "C:/Users/HP/OneDrive/Desktop/SEM Project/Job_data_new.csv"
jobs_df = pd.read_csv(DATASET_PATH)

# Extract all skills
all_skills = []
for skills in jobs_df["job_skills"].dropna():
    all_skills.extend([s.strip() for s in skills.split(",")])

# Count skill frequencies
skill_counts = Counter(all_skills)

# Normalize skill demand 0–10
max_count = max(skill_counts.values()) if skill_counts else 1
normalized_skill_demand = {
    skill: (count / max_count) * 10
    for skill, count in skill_counts.items()
}

# Top 10 overall skills
TOP_SKILLS = [skill for skill, _ in skill_counts.most_common(10)]

# ------------------- ML Recommendation Setup -------------------
unique_skills = list(set(all_skills))
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(unique_skills)


def recommend_skills(employee_skills, top_n=5):
    """
    Recommend top N new skills for an employee based on cosine similarity
    """
    if not employee_skills:
        return TOP_SKILLS[:top_n]

    emp_profile = " ".join(employee_skills)
    emp_vector = vectorizer.transform([emp_profile])
    similarities = cosine_similarity(emp_vector, tfidf_matrix).flatten()
    ranked_indices = similarities.argsort()[::-1]

    recommended = []
    for idx in ranked_indices:
        skill = unique_skills[idx]
        if skill not in employee_skills:
            recommended.append(skill)
        if len(recommended) >= top_n:
            break
    return recommended


# ------------------- Utility Function -------------------
def normalize_skills(skills):
    """Ensure skills are stored as clean strings"""
    clean_skills = []
    for s in skills:
        if isinstance(s, dict) and "skill" in s:
            clean_skills.append(s["skill"].strip())
        elif isinstance(s, str):
            clean_skills.append(s.strip())
    return clean_skills


def compute_employee_drift(emp_id):
    """Recompute drift for one employee"""
    emp = employees_col.find_one({"emp_id": emp_id})
    if not emp:
        return

    emp_skills = normalize_skills(emp.get("skills", []))
    drift_results = []

    for skill_name in emp_skills:
        emp_score = 1
        market_demand = normalized_skill_demand.get(skill_name, 0)
        drift_score = round(market_demand - emp_score, 3)

        drift_results.append({
            "emp_id": emp["emp_id"],
            "emp_name": emp["emp_name"],
            "skill": skill_name,
            "emp_skill_score": emp_score,
            "market_demand": round(market_demand, 3),
            "drift_score": drift_score,
            "calculated_at": datetime.now()
        })

    drift_col.delete_many({"emp_id": emp_id})
    if drift_results:
        drift_col.insert_many(drift_results)


# ------------------- Auth helpers -------------------
def login_required(role=None):
    """
    Decorator to protect routes.
    - if role is None: any logged-in user allowed.
    - if role == 'employer' : only employer allowed.
    - if role == 'employee' : only employee allowed (and emp_id match for dashboard route).
    """
    def decorator(f):
        @wraps(f)
        def wrapped(*args, **kwargs):
            if "username" not in session:
                return redirect(url_for("login"))
            if role == "employer" and session.get("role") != "employer":
                return "Forbidden", 403
            if role == "employee" and session.get("role") != "employee":
                return "Forbidden", 403
            return f(*args, **kwargs)
        return wrapped
    return decorator


# ------------------- Routes: Auth & Landing -------------------
@app.route("/register/employer", methods=["GET", "POST"])
def register_employer():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        if not username or not password:
            flash("Username and password required", "error")
            return render_template("register_employer.html")

        if users_col.find_one({"username": username}):
            flash("Username already exists", "error")
            return render_template("register_employer.html")

        hashed_pw = generate_password_hash(password)
        users_col.insert_one({
            "username": username,
            "password": hashed_pw,
            "role": "employer"
        })
        flash("Registration successful. Please login.", "success")
        return redirect(url_for("login_employer"))

    return render_template("register_employer.html")

@app.route("/register/employee", methods=["GET", "POST"])
def register_employee():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        emp_id = request.form.get("emp_id")

        if not username or not password or not emp_id:
            flash("All fields required", "error")
            return render_template("register_employee.html")

        if users_col.find_one({"username": username}):
            flash("Username already exists", "error")
            return render_template("register_employee.html")

        hashed_pw = generate_password_hash(password)
        users_col.insert_one({
            "username": username,
            "password": hashed_pw,
            "role": "employee",
            "emp_id": emp_id
        })
        flash("Registration successful. Please login.", "success")
        return redirect(url_for("login_employee"))

    return render_template("register_employee.html")


@app.route("/", methods=["GET"])
def landing():
    """
    Landing page: choose role (employee / employer).
    Template: landing.html (a simple page with two links/buttons to /login/employer and /login/employee)
    """
    return render_template("landing.html")


@app.route("/login", methods=["GET"])
def login():
    """Redirect to role selection landing (or show a generic login chooser)"""
    return redirect(url_for("landing"))



@app.route("/login/employer", methods=["GET", "POST"])
def login_employer():
    """
    Employer login - uses users collection (role == 'employer').
    Template: login_employer.html (username + password form POSTing to same route)
    """
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        user = users_col.find_one({"username": username, "role": "employer"})
        if user and check_password_hash(user["password"], password):
            session["username"] = username
            session["role"] = "employer"
            # optional: session.permanent = True
            return redirect(url_for("dashboard_employer"))
        flash("Invalid credentials", "error")
        return render_template("login_employer.html", username=username)
    return render_template("login_employer.html")


@app.route("/login/employee", methods=["GET", "POST"])
def login_employee():
    """
    Employee login - uses users collection with role == 'employee'.
    The user document should include 'emp_id' for mapping.
    Template: login_employee.html (username + password OR emp_id + username depending on your seeding)
    """
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        # find employee user by username
        user = users_col.find_one({"username": username, "role": "employee"})
        if user and check_password_hash(user["password"], password):
            session["username"] = username
            session["role"] = "employee"
            session["emp_id"] = user.get("emp_id")
            return redirect(url_for("dashboard_employee", emp_id=session["emp_id"]))
        # fallback: allow login by emp_id + emp_name (no password) if user record not present
        emp_id = request.form.get("emp_id")
        emp_name = request.form.get("emp_name")
        if emp_id and emp_name:
            emp = employees_col.find_one({"emp_id": emp_id, "emp_name": emp_name})
            if emp:
                session["username"] = emp_name
                session["role"] = "employee"
                session["emp_id"] = emp_id
                return redirect(url_for("dashboard_employee", emp_id=emp_id))
        flash("Invalid employee credentials", "error")
        return render_template("login_employee.html", username=username)
    return render_template("login_employee.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("landing"))


# ------------------- Dashboards (role-protected) -------------------
@app.route("/dashboard/employer")
@login_required(role="employer")
def dashboard_employer():
    """Employer dashboard - shows all employees (this is your previous index behavior).
       Template: dashboard_employer.html (you can reuse your old index.html content here).
    """
    all_emps = list(employees_col.find({}, {"_id": 0}))

    for emp in all_emps:
        emp_skills = normalize_skills(emp.get("skills", []))

        emp_drift = list(drift_col.find({"emp_id": emp["emp_id"]}, {"_id": 0}))
        emp["drift_results"] = emp_drift

        emp["total_drift"] = round(sum([d.get("market_demand", 0) for d in emp_drift]), 3)
        emp["recommended_skills"] = recommend_skills(emp_skills, top_n=5)

    return render_template("dashboard_employer.html", employees=all_emps, user=session.get("username"))


@app.route("/dashboard/employee/<emp_id>")
@login_required(role="employee")
def dashboard_employee(emp_id):
    """Employee dashboard - shows only the logged-in employee's data.
       Template: dashboard_employee.html
    """
    # ensure the session emp_id matches the requested emp_id (prevent users viewing others)
    sess_emp = session.get("emp_id")
    if sess_emp and sess_emp != emp_id:
        return "Forbidden", 403

    emp = employees_col.find_one({"emp_id": emp_id}, {"_id": 0})
    if not emp:
        return "Employee not found", 404

    # recompute drift for this employee just in case
    compute_employee_drift(emp_id)

    emp_skills = normalize_skills(emp.get("skills", []))
    emp_drift = list(drift_col.find({"emp_id": emp_id}, {"_id": 0}))

    emp["drift_results"] = emp_drift
    emp["total_drift"] = round(sum([d.get("market_demand", 0) for d in emp_drift]), 3)
    emp["recommended_skills"] = recommend_skills(emp_skills, top_n=5)

    return render_template("dashboard_employee.html", emp=emp, user=session.get("username"))


# ------------------- API endpoints (preserve existing functionality) -------------------
@app.route("/add_employee", methods=["POST"])
@login_required()  # allow any logged-in user to add/update (employer or employee)
def add_employee():
    """Add or update employee, then recompute drift"""
    data = request.json
    emp_id = data.get("emp_id")
    emp_name = data.get("emp_name")
    skills = data.get("skills", [])

    if not emp_id or not emp_name:
        return jsonify({"error": "emp_id and emp_name are required"}), 400

    clean_skills = normalize_skills(skills)

    employees_col.update_one(
        {"emp_id": emp_id},
        {"$set": {"emp_name": emp_name}, "$addToSet": {"skills": {"$each": clean_skills}}},
        upsert=True
    )

    compute_employee_drift(emp_id)
    return jsonify({"message": f"Employee {emp_id} updated and drift recalculated"})


@app.route("/remove_skill/<emp_id>", methods=["POST"])
@login_required()
def remove_skill(emp_id):
    """Remove a skill and update drift"""
    data = request.json
    skill_to_remove = data.get("skill")
    if not skill_to_remove:
        return jsonify({"error": "No skill provided"}), 400

    employees_col.update_one(
        {"emp_id": emp_id},
        {"$pull": {"skills": skill_to_remove}}
    )

    drift_col.delete_many({"emp_id": emp_id, "skill": skill_to_remove})
    compute_employee_drift(emp_id)
    return jsonify({"message": f"Skill '{skill_to_remove}' removed and drift updated"})


@app.route("/compute_drift", methods=["POST"])
@login_required(role="employer")  # only employer can run global recompute
def compute_all_employees_drift():
    """Recompute drift for all employees"""
    all_emps = employees_col.find({})
    for emp in all_emps:
        compute_employee_drift(emp["emp_id"])
    return jsonify({"message": "Drift recomputed for all employees"})


@app.route("/drift_results/<emp_id>", methods=["GET"])
@login_required()
def get_drift(emp_id):
    results = list(drift_col.find({"emp_id": emp_id}, {"_id": 0}))
    if not results:
        return jsonify({"message": "No drift results found"})
    return jsonify(results)


# ------------------- Run App -------------------
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
