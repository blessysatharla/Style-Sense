from flask import Flask, render_template, request, redirect, session
import os
import cv2
import numpy as np
from datetime import datetime
from dotenv import load_dotenv
from groq import Groq
from db_config import get_db_connection

# -------------------- SETUP -------------------- #
os.makedirs("static/uploads", exist_ok=True)

GENDER_PROTO = "models/gender_deploy.prototxt"
GENDER_MODEL = "models/gender_net.caffemodel"

face_net = cv2.dnn.readNetFromTensorflow(
    "models/opencv_face_detector_uint8.pb",
    "models/opencv_face_detector.pbtxt"
)

gender_net = cv2.dnn.readNetFromCaffe(GENDER_PROTO, GENDER_MODEL)
print("Gender net empty?", gender_net.empty())
print("Face net empty?", face_net.empty())

print("🔥🔥🔥 NEW VERSION RUNNING - THIS SHOULD APPEAR IN TERMINAL 🔥🔥🔥")
print("🔥 RUNNING THIS FILE:", __file__)

load_dotenv()
print("Groq key:", os.getenv("GROQ_API_KEY"))

app = Flask(__name__)
app.secret_key = "stylesense_secret_key"
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# -------------------- DISABLE CACHE -------------------- #
@app.after_request
def add_header(response):
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

# -------------------- FILTER DETECTION -------------------- #
def detect_filtered_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return False

    img = cv2.resize(img, (512, 512))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    score = 0  # FILTER SCORE

    lap = cv2.Laplacian(gray, cv2.CV_64F).var()
    if lap < 35:
        score += 2

    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    detail_loss = np.mean(cv2.absdiff(gray, blur))
    if detail_loss < 6:
        score += 2

    avg_sat = np.mean(hsv[:, :, 1])
    if avg_sat > 135 or avg_sat < 35:
        score += 1

    b, g, r = cv2.split(img)
    if abs(np.mean(r) - np.mean(g)) > 45 or abs(np.mean(r) - np.mean(b)) > 45:
        score += 1

    edges = cv2.Canny(gray, 80, 160)
    edge_density = np.sum(edges > 0) / (512 * 512)
    if edge_density < 0.015:
        score += 1

    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    if np.std(hist) < 350:
        score += 1

    print("FILTER SCORE:", score)
    return score >= 3

# -------------------- GENDER DETECTION -------------------- #
def detect_gender(image_path, confidence_threshold=0.6):
    """
    Robust gender detection:
    - Uses OpenCV DNN face detector
    - Picks the largest detected face
    - Uses Caffe gender net
    - Returns 'Male', 'Female', or 'Unknown' based on confidence
    """
    img = cv2.imread(image_path)
    if img is None:
        print("Image not found:", image_path)
        return "Unknown"

    h, w = img.shape[:2]

    # Load face detector
    face_net_local = cv2.dnn.readNetFromTensorflow(
        "models/opencv_face_detector_uint8.pb",
        "models/opencv_face_detector.pbtxt"
    )

    blob = cv2.dnn.blobFromImage(img, 1.0, (300, 300), [104, 117, 123], swapRB=False)
    face_net_local.setInput(blob)
    detections = face_net_local.forward()

    if detections.shape[2] == 0:
        print("No faces detected")
        return "Unknown"

    # Find the **largest face**
    max_area = 0
    face_box = None
    for i in range(detections.shape[2]):
        conf = detections[0, 0, i, 2]
        if conf < 0.7:
            continue
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        area = (x2 - x1) * (y2 - y1)
        if area > max_area:
            max_area = area
            face_box = (x1, y1, x2, y2)

    if face_box is None:
        print("No confident face detected")
        return "Unknown"

    x1, y1, x2, y2 = face_box
    face_img = img[y1:y2, x1:x2]

    # Load gender net
    gender_net_local = cv2.dnn.readNetFromCaffe(GENDER_PROTO, GENDER_MODEL)
    
    # Preprocess face for gender net
    blob = cv2.dnn.blobFromImage(
        face_img,
        scalefactor=1.0,
        size=(227, 227),
        mean=(78.4263377603, 87.7689143744, 114.895847746),
        swapRB=False
    )
    gender_net_local.setInput(blob)
    preds = gender_net_local.forward()[0]
    predicted_gender = ['Male', 'Female'][preds.argmax()]
    confidence = preds.max()

    print(f"Detected gender: {predicted_gender}, Confidence: {confidence:.2f}")

    if confidence < confidence_threshold:
        return "Unknown"

    return predicted_gender

# -------------------- AI RECOMMENDATION -------------------- #
def get_ai_recommendation(skin_tone, gender):
    recommendations = {
        'Male': {
            'Fair': {'casual':['Navy blue polo shirt','Beige chinos','White sneakers'], 'formal':['Light grey suit','Brown dress shoes','Silver watch'], 'party':['Black button-down shirt','Dark jeans','Chelsea boots']},
            'Medium': {'casual':['Olive green t-shirt','Navy shorts','Brown loafers'], 'formal':['Navy blue suit','Black oxfords','Leather belt'], 'party':['White dress shirt','Slim fit trousers','Black boots']},
            'Olive': {'casual':['White crew neck','Khaki pants','Tan sneakers'], 'formal':['Charcoal suit','Dark brown shoes','Gold watch'], 'party':['Burgundy shirt','Black jeans','Brown dress boots']},
            'Deep': {'casual':['Bright colored t-shirt','Dark denim','White canvas shoes'], 'formal':['Black suit','Black leather shoes','Silver accessories'], 'party':['Royal blue shirt','Black trousers','Black dress shoes']}
        },
        'Female': {
            'Fair': {'casual':['Pastel blouse','White skirt','Ballet flats'], 'formal':['Pink dress','Nude heels','Pearl necklace'], 'party':['Sequin top','Black pants','Strappy heels']},
            'Medium': {'casual':['Floral top','Blue jeans','White sneakers'], 'formal':['Red dress','Black pumps','Gold earrings'], 'party':['Metallic top','Dark skirt','High heels']},
            'Olive': {'casual':['White shirt','Beige pants','Tan sandals'], 'formal':['Green dress','Brown heels','Bronze jewelry'], 'party':['Purple top','Black leggings','Ankle boots']},
            'Deep': {'casual':['Bright yellow top','White shorts','Colorful sneakers'], 'formal':['Royal blue dress','Gold heels','Statement jewelry'], 'party':['Gold sequin dress','Black heels','Bold accessories']}
        }
    }

    if gender in recommendations and skin_tone in recommendations[gender]:
        recs = recommendations[gender][skin_tone]
    else:
        recs = {'casual':['Navy t-shirt','Blue jeans','White sneakers'], 'formal':['Black suit','Black shoes','Silver watch'], 'party':['White shirt','Black pants','Black shoes']}

    output = f"""Skin Tone: {skin_tone}
Gender: {gender}

Casual Wear:
- Top: {recs['casual'][0]}
- Bottom: {recs['casual'][1]}
- Shoes: {recs['casual'][2]}

Formal Wear:
- Outfit: {recs['formal'][0]}
- Shoes: {recs['formal'][1]}
- Accessories: {recs['formal'][2]}

Party Wear:
- Outfit: {recs['party'][0]}
- Shoes: {recs['party'][1]}
- Accessories: {recs['party'][2]}"""
    return output.replace('\n','<br>')

# -------------------- ROUTES -------------------- #
def get_now(): 
    return int(datetime.now().timestamp())

@app.route("/test")
def test():
    print("=== TEST ROUTE CALLED ===")
    return "TEST ROUTE WORKING!"

@app.route("/")
def welcome():
    return render_template("welcome.html", now=get_now())

@app.route("/register", methods=["GET","POST"])
def register():
    if request.method=="POST":
        username=request.form["username"]
        password=request.form["password"]
        db=get_db_connection()
        cursor=db.cursor()
        cursor.execute("INSERT INTO users (username,password) VALUES (%s,%s)",(username,password))
        db.commit()
        db.close()
        return redirect("/login")
    return render_template("register.html", now=get_now())

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method=="POST":
        username=request.form["username"]
        password=request.form["password"]
        db=get_db_connection()
        cursor=db.cursor(dictionary=True)
        cursor.execute("SELECT * FROM users WHERE username=%s",(username,))
        user=cursor.fetchone()
        db.close()
        if user and user["password"]==password:
            session["user_id"]=user["id"]
            session["username"]=user["username"]
            return redirect("/home")
        else:
            return "Invalid Login"
    return render_template("login.html", now=get_now())

@app.route("/home")
def home():
    if "user_id" not in session:
        return redirect("/login")
    return render_template("home.html", now=get_now())

@app.route("/style")
def style():
    return render_template("style.html", now=get_now())

def detect_skin_tone(image_path):
    return 'Deep'  # placeholder

@app.route("/analyze", methods=["POST"])
def analyze():
    if "user_id" not in session:
        return redirect("/login")
    file=request.files.get("image")
    if not file:
        return render_template("style.html", alert="Please upload an image.", now=get_now())
    filepath=os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    if detect_filtered_image(filepath):
        return render_template("style.html", alert="Filtered image not allowed.", now=get_now())

    gender_to_use = detect_gender(filepath, confidence_threshold=0.6)
    skin_tone = detect_skin_tone(filepath)
    recommendation = get_ai_recommendation(skin_tone, gender_to_use)

    print("Detected gender:", gender_to_use)
    print("Detected skin tone:", skin_tone)
    print("Recommendation:", recommendation)

    db=get_db_connection()
    cursor=db.cursor()
    cursor.execute("INSERT INTO history (user_id, skin_tone, gender, recommendation) VALUES (%s,%s,%s,%s)",
                   (session["user_id"], skin_tone, gender_to_use, recommendation))
    db.commit()
    cursor.close()
    db.close()

    return render_template("style.html", skin_tone=skin_tone, recommendation=recommendation, image=file.filename, now=get_now())

@app.route("/history")
def history():
    if "user_id" not in session:
        return redirect("/login")
    db=get_db_connection()
    cursor=db.cursor(dictionary=True)
    cursor.execute("SELECT skin_tone, gender, recommendation, created_at FROM history WHERE user_id=%s ORDER BY created_at DESC",
                   (session["user_id"],))
    records=cursor.fetchall()
    db.close()
    return render_template("history.html", records=records, now=get_now())

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

# -------------------- RUN APP -------------------- #
if __name__=="__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=True)
