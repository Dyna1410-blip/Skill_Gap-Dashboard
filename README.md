# 🧠 Skill Gap Analysis & Recommendation System

A smart web-based platform that helps **employers** and **employees** understand current **skill gaps**, **market skill demand**, and receive **AI-powered skill recommendations** using **Machine Learning (TF-IDF + Cosine Similarity)**.

---

## Overview

In today's fast-changing job market, employees must keep up with evolving skill demands.  
This project identifies **skill gaps** between employee skills and **market demand**, then provides personalized **skill upgrade recommendations**.

It combines:
- Data-driven skill frequency analysis from real job datasets  
- Machine Learning (TF-IDF based content recommendation)  
- MongoDB integration for persistent employee data  
- Role-based login for employers & employees  
- Interactive dashboards built with Flask + Bootstrap  

---

##  Features

### **User Roles**
- **Employer**
  - Login to view **all employees**
  - See skill gap results, total market relevance, and ML-based recommendations
  - Add or update employees and their skill sets
  - Recompute skill gaps for all employees

- **Employee**
  - Login to view **their own skill data only**
  - See personal skill gap and recommended next skills
  - Protected dashboard — employees cannot access others’ data

---

### **Machine Learning Component**
The ML model uses a **Content-Based Recommendation System** powered by **TF-IDF Vectorization** and **Cosine Similarity**.

#### Steps:
1. Extract all skills from job market dataset 
2. Compute **TF-IDF vectors** to capture skill relevance and uniqueness
3. Represent employee skill profile as a combined text vector
4. Measure cosine similarity between employee profile and all other skills
5. Recommend **top-N most relevant new skills** not already in the employee’s profile

#### Why TF-IDF?
- Simple yet powerful for text-based data like skill names
- Captures importance of each skill across the dataset
- No need for labeled training data (unsupervised)
- Lightweight and easily interpretable

---

###  **System Architecture**

**Frontend:**  
- HTML5, CSS3, Bootstrap 5  
- Templates: `landing.html`, `login_employer.html`, `login_employee.html`, `dashboard_employer.html`, `dashboard_employee.html`, `register.html`

**Backend:**  
- Flask web framework  
- MongoDB database (with collections):
  - `employees`
  - `skill_gap_results`
  - `users` (for login credentials)

**Machine Learning:**  
- `scikit-learn` for TF-IDF and similarity computation  
- `pandas` for dataset preprocessing  

---

##  Database Collections

| Collection | Description |
|-------------|-------------|
| `users` | Stores hashed usernames, passwords, and roles (employee/employer) |
| `employees` | Employee info with emp_id, emp_name, and skill list |
| `skill_gap_results` | Computed skill relevance & market demand values |

---

##  Authentication Flow

1. On the **landing page**, choose `Employee` or `Employer`.
2. Login or Register (user data saved in MongoDB with hashed passwords).
3. Based on role:
   - Employer → `/dashboard/employer`
   - Employee → `/dashboard/employee/<emp_id>`
4. Flask session ensures role-based access and data isolation.

---

##  Skill Gap Computation

Each employee’s skill set is compared against normalized market demand values.

```python
gap_score = market_demand - employee_skill_score
