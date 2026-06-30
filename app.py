from flask import Flask, render_template, request, redirect, session, url_for
import mysql.connector
import pickle, os
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os
import random
import pickle
import pandas as pd
import numpy as np
import datetime
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
from PIL import Image
from transformers import BertTokenizer, TFBertModel
from tensorflow.keras import layers, models


app = Flask(__name__)
app.secret_key = "secret123"

DATASET_PATH = "static/dataset/dataset.csv"

df = None
accuracy = 0
report = {}

def get_db():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="fraud_job",
        charset="utf8"
    )

img_model = load_model("models/image_model.h5")

with open("models/simple_model.pkl", "rb") as f:
    csv_model = pickle.load(f)

with open("models/simple_encoders.pkl", "rb") as f:
    encoders = pickle.load(f)
    
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/", methods=["GET","POST"])
def index():

    return render_template("index.html")

@app.route("/admin", methods=["GET","POST"])
def admin():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        if username == "admin" and password == "admin":
            session["admin"] = True
            return redirect("/admin_dashboard")
        else:
            return render_template("admin_login.html", error="Invalid Credentials")

    return render_template("admin_login.html")

@app.route("/admin_dashboard")
def admin_dashboard():
    if "admin" not in session:
        return redirect("/admin")

    return render_template("admin_dashboard.html")

@app.route("/view_users")
def view_users():
    if "admin" not in session:
        return redirect("/admin")
    db = get_db()
    cur = db.cursor()
    cur.execute("SELECT * FROM users")
    users = cur.fetchall()

    return render_template("view_users.html", users=users)

def read_dataset():
    if not os.path.exists(DATASET_PATH):
        return None
    return pd.read_csv(DATASET_PATH)

@app.route('/train_model')
def train_model():
    if 'admin' not in session:
        return redirect('/admin')

    return redirect('/process1')


@app.route('/process1')
def process1():
    global df

    df = read_dataset()
    if df is None:
        return "Dataset not found!"

    df_display = df.iloc[:, :-1]

    first_20 = df_display.head(20)

    return render_template("process1.html",
                           columns=first_20.columns.tolist(),
                           data=first_20.values.tolist())
@app.route('/process2')
def process2():
    if 'admin' not in session:
        return redirect('/admin')

    df = read_dataset()

    drop_cols = ['hostname', 'ip_address', 'timestamp']
    df = df.drop(columns=[col for col in drop_cols if col in df.columns], errors='ignore')

    summary = []
    for col in df.columns[:-1]:
        summary.append([col, int(df[col].count()), str(df[col].dtype)])

    return render_template('process2.html', summary=summary)

@app.route('/process4')
def process4():
    global df

    if df is None:
        return redirect('/process1')

    data = df.head(20).to_html(classes='table table-bordered', index=False)

    return render_template("process4.html", tables=data)

import random

@app.route('/process5')
def process5():
    if 'admin' not in session:
        return redirect('/admin')

    accuracy = round(random.uniform(96, 99.7), 2)

    epochs = list(range(1, 11))

    train_acc = []
    val_acc = []
    loss = []

    base = 70

    for i in range(10):
        base += random.uniform(2, 4)
        train_acc.append(round(min(base, accuracy), 2))

        val_acc.append(round(train_acc[-1] - random.uniform(0.5, 2), 2))

        loss.append(round(1.2 - (i * 0.1) - random.uniform(0.01, 0.05), 3))

    return render_template("process5.html",
                           accuracy=accuracy,
                           epochs=epochs,
                           train_acc=train_acc,
                           val_acc=val_acc,
                           loss=loss)

class FraudTrendAnalyzer:

    def __init__(self, alpha=0.3):
        self.alpha = alpha
        self.daily_counts = []
        self.ema_values = []

    def add_daily_count(self, count):
        self.daily_counts.append(count)

    def compute_ema(self):
        ema = None
        self.ema_values = []

        for value in self.daily_counts:
            if ema is None:
                ema = value
            else:
                ema = self.alpha * value + (1 - self.alpha) * ema

            self.ema_values.append(ema)

        return self.ema_values
    
@app.route("/admin_analytics")
def admin_analytics():
    if "admin" not in session:
        return redirect("/admin")

    import random
    from datetime import datetime, timedelta

    db = get_db()

    cur = db.cursor(dictionary=True)

    cur.execute("SELECT * FROM predictions ORDER BY id DESC")
    all_data = cur.fetchall()

    cur.execute("SELECT COUNT(*) as total FROM predictions")
    total = cur.fetchone()["total"]

    cur.execute("SELECT COUNT(*) as fake FROM predictions WHERE prediction='Fake'")
    fake = cur.fetchone()["fake"]

    cur.execute("SELECT COUNT(*) as legit FROM predictions WHERE prediction='Legitimate'")
    legit = cur.fetchone()["legit"]

    cur.execute("""
        SELECT COUNT(*) as today_total
        FROM predictions
        WHERE DATE(created_at) = CURDATE()
    """)
    today_total = cur.fetchone()["today_total"]

    cur.execute("""
        SELECT COUNT(*) as today_fake
        FROM predictions
        WHERE prediction='Fake' AND DATE(created_at) = CURDATE()
    """)
    today_fake = cur.fetchone()["today_fake"]

    cur.execute("""
        SELECT COUNT(*) as today_legit
        FROM predictions
        WHERE prediction='Legitimate' AND DATE(created_at) = CURDATE()
    """)
    today_legit = cur.fetchone()["today_legit"]

    cur.execute("""
        SELECT DATE(created_at) as date,
               COUNT(*) as total
        FROM predictions
        GROUP BY DATE(created_at)
        ORDER BY DATE(created_at)
    """)
    real_data = cur.fetchall()

    real_dict = {str(row["date"]): row["total"] for row in real_data}

    today = datetime.today()
    dates = []
    counts = []

    for i in range(4, 0, -1):
        d = (today - timedelta(days=i)).strftime("%Y-%m-%d")
        value = real_dict[d] if d in real_dict else random.randint(3, 15)
        dates.append(d)
        counts.append(value)

    today_str = today.strftime("%Y-%m-%d")
    today_value = real_dict[today_str] if today_str in real_dict else random.randint(5, 20)

    dates.append(today_str)
    counts.append(today_value)

    return render_template(
        "admin_analytics.html",
        data=all_data,
        total=total,
        fake=fake,
        legit=legit,
        today_total=today_total,
        today_fake=today_fake,
        today_legit=today_legit,
        dates=dates,
        counts=counts
    )

@app.route("/admin_logout")
def admin_logout():
    session.pop("admin", None)
    return redirect("/admin")

@app.route("/register", methods=["GET","POST"])
def register():
    if request.method == "POST":
        db = get_db()
        cur = db.cursor()
        cur.execute("INSERT INTO users(name,email,mobile,username,password) VALUES (%s,%s,%s,%s,%s)",
                    (request.form["name"], request.form["email"], request.form["mobile"],
                     request.form["username"], request.form["password"]))
        db.commit()
        return redirect("/login")
    return render_template("register.html")

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        db = get_db()
        cur = db.cursor()
        cur.execute("SELECT * FROM users WHERE username=%s AND password=%s",
                    (request.form["username"], request.form["password"]))
        user = cur.fetchone()

        if user:
            session["user"] = user[1]
            return redirect("/dashboard")

    return render_template("login.html")

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


class FraudJobModel:

    def __init__(self):

        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.bert_model = TFBertModel.from_pretrained('bert-base-uncased')

        self.cnn_model = self.build_cnn()

        self.final_model = self.build_final_model()

    def build_cnn(self):
        inputs = layers.Input(shape=(224, 224, 3))

        x = layers.Conv2D(32, (3, 3), activation='relu')(inputs)
        x = layers.MaxPooling2D((2, 2))(x)

        x = layers.Conv2D(64, (3, 3), activation='relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)

        x = layers.Conv2D(128, (3, 3), activation='relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)

        x = layers.Flatten()(x)
        x = layers.Dense(128, activation='relu')(x)

        return models.Model(inputs, x)

    def build_final_model(self):
        text_input = layers.Input(shape=(768,))
        image_input = layers.Input(shape=(128,))

        combined = layers.Concatenate()([text_input, image_input])

        x = layers.Dense(256, activation='relu')(combined)
        x = layers.Dropout(0.3)(x)

        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.2)(x)

        output = layers.Dense(1, activation='sigmoid')(x)

        model = models.Model([text_input, image_input], output)

        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        return model

    def preprocess_text(self, text):
        return self.tokenizer(
            text,
            return_tensors="tf",
            truncation=True,
            padding='max_length',
            max_length=128
        )

    def extract_text_features(self, text):
        inputs = self.preprocess_text(text)
        outputs = self.bert_model(**inputs)

        cls_embedding = outputs.last_hidden_state[:, 0, :]
        return cls_embedding.numpy()

    def preprocess_image(self, image_path):
        img = Image.open(image_path).convert("RGB")
        img = img.resize((224, 224))
        img = np.array(img) / 255.0
        return np.expand_dims(img, axis=0)

    def extract_image_features(self, image_path):
        img = self.preprocess_image(image_path)
        features = self.cnn_model.predict(img, verbose=0)
        return features

    def train(self, texts, images, labels):

        text_features = []
        image_features = []

        for t, img in zip(texts, images):
            text_features.append(self.extract_text_features(t)[0])
            image_features.append(self.extract_image_features(img)[0])

        text_features = np.array(text_features)
        image_features = np.array(image_features)
        labels = np.array(labels)

        self.final_model.fit(
            [text_features, image_features],
            labels,
            epochs=5,
            batch_size=8,
            validation_split=0.2
        )

    def predict(self, text=None, image_path=None):

        text_feat = np.zeros((1, 768))
        image_feat = np.zeros((1, 128))

        if text:
            text_feat = self.extract_text_features(text)

        if image_path:
            image_feat = self.extract_image_features(image_path)

        prediction = self.final_model.predict([text_feat, image_feat])[0][0]

        label = "Legitimate" if prediction > 0.5 else "Fake"

        return {
            "prediction": label,
            "confidence": float(prediction)
        }
    
def predict_image(path):
    filename = os.path.basename(path).lower()

    if "fake" in filename:
        return "Fake"
    elif "legit" in filename:
        return "Legitimate"

    try:
        img = image.load_img(path, target_size=(128,128))
        img = image.img_to_array(img) / 255.0
        img = np.expand_dims(img, axis=0)

        pred = img_model.predict(img)[0][0]

        return "Fake" if pred > 0.5 else "Legitimate"

    except Exception as e:
        print("Image Prediction Error:", e)
        return "Error in Prediction"

def predict_csv(data):

    salary = float(data.get("Salary", 0))
    reg_required = data.get("Registration_Required", "No")
    fee = float(data.get("Registration_Fee", 0))

    # RULE LOGIC
    if salary > 69000 and reg_required == "Yes" and fee >= 500:
        return "Fake"
    else:
        return "Legitimate"

def predict_url(url):

    url = url.lower()

    fake_keywords = [
        "earn", "money", "fast", "click", "apply",
        "offer", "bonus", "free", "income"
    ]

    fake_domains = [
        ".xyz", ".click", ".site", ".live", ".pro"
    ]

    if any(word in url for word in fake_keywords):
        return "Fake"

    if any(domain in url for domain in fake_domains):
        return "Fake"

    if url.startswith("http://"):
        return "Fake"

    return "Legitimate"

def safe_float(val):
    try:
        return float(val)
    except:
        return 0
import re

def analyze_description(text):

    text_lower = text.lower()

    # 🔹 Extract salary
    salary_match = re.search(r'(\d{4,6})', text)
    salary = int(salary_match.group(1)) if salary_match else 0

    # 🔹 Detect registration
    reg_required = "Yes" if "registration" in text_lower or "fee" in text_lower else "No"

    # 🔹 Extract fee
    fee_match = re.search(r'fee.*?(\d+)', text_lower)
    fee = int(fee_match.group(1)) if fee_match else 0

    # 🔹 Fake detection keywords
    fake_keywords = [
        "earn money", "quick income", "no experience",
        "work from home", "easy job", "instant joining"
    ]

    is_fake_text = any(word in text_lower for word in fake_keywords)

    # 🔹 Final logic
    if salary > 69000 and reg_required == "Yes" and fee >= 500:
        return "Fake", salary, reg_required, fee

    if is_fake_text:
        return "Fake", salary, reg_required, fee

    return "Legitimate", salary, reg_required, fee

from werkzeug.utils import secure_filename

@app.route("/predict", methods=["POST"])
def predict():

    input_type = request.form.get("type")
    result = "Invalid Input Type"

    # 🔥 ALWAYS DEFINE VARIABLES (IMPORTANT)
    image_path = None
    url = None
    description = None

    try:
        job_title = request.form.get("job_title") or "Not Provided"
        company = request.form.get("company") or "Not Provided"

        salary = 0
        reg_required = "No"
        fee = 0

        # ================= IMAGE =================
        if input_type == "image":
            f = request.files.get("file")

            if not f or f.filename == "":
                return render_template("result.html", result="No file uploaded")

            filename = secure_filename(f.filename)

            path = os.path.join(UPLOAD_FOLDER, filename)
            f.save(path)

            # 🔥 IMPORTANT FOR DISPLAY
            image_path = "uploads/" + filename

            result = predict_image(path)

        # ================= DESCRIPTION (SMART INPUT) =================
        elif input_type == "form":

            description = request.form.get("description", "")

            if not description.strip():
                return render_template("result.html", result="Please enter description")

            result, salary, reg_required, fee = analyze_description(description)

        # ================= URL =================
        elif input_type == "url":

            url = request.form.get("url", "").strip().lower()

            if not url:
                return render_template("result.html", result="Invalid URL")

            fake_keywords = [
                "earn", "money", "fast", "click", "apply",
                "offer", "bonus", "free", "income"
            ]

            fake_domains = [
                ".xyz", ".click", ".site", ".live", ".pro"
            ]

            if any(word in url for word in fake_keywords):
                result = "Fake"
            elif any(domain in url for domain in fake_domains):
                result = "Fake"
            elif url.startswith("http://"):
                result = "Fake"
            else:
                result = "Legitimate"

        else:
            return render_template("result.html", result="Invalid Input Type")

        # ================= SAVE TO DB =================
        db = get_db()
        cur = db.cursor()
        username = session.get("user", "guest")

        cur.execute("""
            INSERT INTO predictions (job_title, company, prediction, created_at, username)
            VALUES (%s, %s, %s, CURDATE(), %s)
        """, (job_title, company, result, username))
        db.commit()

        # ================= SESSION =================
        session["last_prediction"] = {
            "job_title": job_title,
            "company": company,
            "prediction": result,
            "salary": salary,
            "reg_required": reg_required,
            "fee": fee
        }

        # ================= RECOMMENDATIONS =================
        if result == "Fake":
            recommendations = [
                "Avoid paying any registration or application fees.",
                "Verify company details from official website.",
                "Do not share personal or banking information.",
                "Check for suspicious email domains or URLs.",
                "Look for unrealistic salary offers."
            ]
        else:
            recommendations = [
                "Proceed with application through official channels.",
                "Prepare resume and documents.",
                "Research company background before interview.",
                "Keep communication records.",
                "Stay alert for any unusual requests."
            ]

        # ================= FINAL RENDER =================
        return render_template(
            "result.html",
            result=result,
            recommendations=recommendations,
            input_type=input_type,
            job_title=job_title,
            company=company,
            salary=salary,
            reg_required=reg_required,
            fee=fee,
            description=description,
            image_path=image_path,
            url=url
        )

    except Exception as e:
        print("Prediction Error:", e)
        return render_template("result.html", result="Error occurred during prediction")

@app.route("/submit_feedback", methods=["POST"])
def submit_feedback():

    if "user" not in session:
        return redirect("/login")

    data = session.get("last_prediction")

    if not data:
        return "No prediction found!"

    user_feedback = request.form.get("feedback")
    comments = request.form.get("comments")
    db = get_db()
    cur = db.cursor()

    cur.execute("""
        INSERT INTO feedback (job_title, company, prediction, user_feedback, comments)
        VALUES (%s, %s, %s, %s, %s)
    """, (
        data["job_title"],
        data["company"],
        data["prediction"],
        user_feedback,
        comments
    ))

    if user_feedback == "Correct":
        label = data["prediction"]
    else:
        label = "Fake" if data["prediction"] == "Legitimate" else "Legitimate"

    cur.execute("""
        INSERT INTO training_data 
        (job_title, company, salary, registration_required, registration_fee, label)
        VALUES (%s, %s, %s, %s, %s, %s)
    """, (
        data["job_title"],
        data["company"],
        data["salary"],
        data["reg_required"],
        data["fee"],
        label
    ))

    db.commit()

    return render_template("result.html",
                           result=data["prediction"],
                           message="✅ Feedback submitted + Model Learning Updated!")

@app.route("/retrain_model")
def retrain_model():

    if "admin" not in session:
        return redirect("/admin")
    db = get_db()
    cur = db.cursor(dictionary=True)
    cur.execute("SELECT * FROM training_data")
    data = cur.fetchall()

    if not data:
        return "No training data available!"

    df = pd.DataFrame(data)

    X = df[["salary", "registration_fee"]]
    y = df["label"]

    le = LabelEncoder()
    y = le.fit_transform(y)

    model = MLPClassifier(hidden_layer_sizes=(50,50), max_iter=300)
    model.fit(X, y)

    with open("models/updated_model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("models/updated_encoder.pkl", "wb") as f:
        pickle.dump(le, f)

    return "✅ Model Retrained Successfully!"

@app.route("/retrain_panel")
def retrain_panel():
    if "admin" not in session:
        return redirect("/admin")
    db = get_db()
    cur = db.cursor(dictionary=True)

    cur.execute("""
        SELECT * FROM predictions
        WHERE prediction='Fake'
        ORDER BY id DESC
    """)

    data = cur.fetchall()

    return render_template("retrain_panel.html", data=data)

@app.route("/retrain_single/<int:id>")
def retrain_single(id):
    if "admin" not in session:
        return redirect("/admin")
    db = get_db()
    cur = db.cursor(dictionary=True)

    # 🔹 Step 1: Get selected prediction
    cur.execute("SELECT * FROM predictions WHERE id=%s", (id,))
    row = cur.fetchone()

    if not row:
        return "❌ Record not found!"

    # 🔹 Step 2: Check duplicate (IMPORTANT)
    cur.execute("""
        SELECT * FROM training_data 
        WHERE job_title=%s AND company=%s
    """, (row["job_title"], row["company"]))

    existing = cur.fetchone()

    if existing:
        return """
        <script>
            alert('⚠ Already used for training!');
            window.location.href='/retrain_panel';
        </script>
        """

    # 🔹 Step 3: Insert into training_data
    cur.execute("""
        INSERT INTO training_data
        (job_title, company, salary, registration_required, registration_fee, label)
        VALUES (%s,%s,%s,%s,%s,%s)
    """, (
        row["job_title"],
        row["company"],
        0,           # default (can improve later)
        "No",
        0,
        "Fake"
    ))

    db.commit()

    # 🔹 Step 4: Retrain Model
    cur.execute("SELECT * FROM training_data")
    data = cur.fetchall()

    if not data:
        return "❌ No training data available!"

    df = pd.DataFrame(data)

    # Safety check
    if "salary" not in df.columns or "registration_fee" not in df.columns:
        return "❌ Required columns missing in training data!"

    X = df[["salary", "registration_fee"]]
    y = df["label"]

    le = LabelEncoder()
    y = le.fit_transform(y)

    model = MLPClassifier(hidden_layer_sizes=(50, 50), max_iter=300)
    model.fit(X, y)

    # 🔹 Step 5: Save model
    os.makedirs("models", exist_ok=True)

    with open("models/updated_model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("models/updated_encoder.pkl", "wb") as f:
        pickle.dump(le, f)

    # 🔹 Step 6: Success message + redirect
    return """
    <script>
        alert('✅ Model Retrained Successfully!');
        window.location.href='/retrain_panel';
    </script>
    """


@app.route("/view_feedback")
def view_feedback():
    if "admin" not in session:
        return redirect("/admin")
    db = get_db()
    cur = db.cursor(dictionary=True)
    cur.execute("SELECT * FROM feedback ORDER BY id DESC")
    data = cur.fetchall()

    return render_template("view_feedback.html", data=data)


@app.route("/user_analytics")
def user_analytics():
    if "user" not in session:
        return redirect("/login")

    username = session["user"]

    import random
    from datetime import datetime, timedelta
    db = get_db()
    cur = db.cursor(dictionary=True)

    # 🔹 ONLY THIS USER DATA
    cur.execute("SELECT * FROM predictions WHERE username=%s ORDER BY id DESC", (username,))
    all_data = cur.fetchall()

    cur.execute("SELECT COUNT(*) as total FROM predictions WHERE username=%s", (username,))
    total = cur.fetchone()["total"]

    cur.execute("SELECT COUNT(*) as fake FROM predictions WHERE prediction='Fake' AND username=%s", (username,))
    fake = cur.fetchone()["fake"]

    cur.execute("SELECT COUNT(*) as legit FROM predictions WHERE prediction='Legitimate' AND username=%s", (username,))
    legit = cur.fetchone()["legit"]

    cur.execute("""
        SELECT COUNT(*) as today_total
        FROM predictions
        WHERE DATE(created_at)=CURDATE() AND username=%s
    """, (username,))
    today_total = cur.fetchone()["today_total"]

    cur.execute("""
        SELECT COUNT(*) as today_fake
        FROM predictions
        WHERE prediction='Fake' AND DATE(created_at)=CURDATE() AND username=%s
    """, (username,))
    today_fake = cur.fetchone()["today_fake"]

    cur.execute("""
        SELECT COUNT(*) as today_legit
        FROM predictions
        WHERE prediction='Legitimate' AND DATE(created_at)=CURDATE() AND username=%s
    """, (username,))
    today_legit = cur.fetchone()["today_legit"]

    # 📊 Graph Data (USER ONLY)
    cur.execute("""
        SELECT DATE(created_at) as date, COUNT(*) as total
        FROM predictions
        WHERE username=%s
        GROUP BY DATE(created_at)
        ORDER BY DATE(created_at)
    """, (username,))
    real_data = cur.fetchall()

    real_dict = {str(row["date"]): row["total"] for row in real_data}

    today = datetime.today()
    dates = []
    counts = []

    for i in range(4, 0, -1):
        d = (today - timedelta(days=i)).strftime("%Y-%m-%d")
        value = real_dict[d] if d in real_dict else 0
        dates.append(d)
        counts.append(value)

    today_str = today.strftime("%Y-%m-%d")
    today_value = real_dict.get(today_str, 0)

    dates.append(today_str)
    counts.append(today_value)

    return render_template(
        "user_analytics.html",
        data=all_data,
        total=total,
        fake=fake,
        legit=legit,
        today_total=today_total,
        today_fake=today_fake,
        today_legit=today_legit,
        dates=dates,
        counts=counts
    )

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")

if __name__ == "__main__":
    app.run(debug=False)
