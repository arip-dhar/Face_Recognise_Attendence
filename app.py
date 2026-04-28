from flask import Flask, render_template, request, Response, session, redirect, url_for, jsonify
import cv2, os, shutil, joblib
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.neighbors import KNeighborsClassifier
from collections import defaultdict
import threading, time

# ================== GLOBALS ==================
app = Flask(__name__)
app.secret_key = "admin123"

camera = None
should_camera_run = False
attendance_active = False
latest_frame = None
frame_lock = threading.Lock()
capture_progress = defaultdict(int)

face_seen_frames = defaultdict(int)
last_attendance_time = {}

# ================== THRESHOLDS ==================
OWNER_DISTANCE_LIMIT = 900
IMPOSTER_DISTANCE_LIMIT = 1300
FACE_CONFIRM_FRAMES = 3

# ================== SETUP FILES ==================
current_date = datetime.today().date()
attendance_file = f"Attendance/Attendance-{current_date.strftime('%m_%d_%y')}.csv"
os.makedirs("Attendance", exist_ok=True)
os.makedirs("static/faces", exist_ok=True)

if not os.path.exists(attendance_file):
    with open(attendance_file, "w") as f:
        f.write("Name,Roll,Time\n")

face_detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# ================== HELPERS ==================
def camera_reader():
    global latest_frame, camera, should_camera_run

    camera = None

    while True:

        if should_camera_run and camera is None:
            camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            camera.set(cv2.CAP_PROP_FPS, 30)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not camera.isOpened():
                print("ERROR: Camera not opening")
                camera.release()
                camera = None
                time.sleep(2)
                continue

        if should_camera_run and camera is not None:

            ret, frame = camera.read()

            if not ret:
                print("Frame read failed... restarting camera")
                camera.release()
                camera = None
                time.sleep(1)
                continue

            with frame_lock:
                latest_frame = frame.copy()

        if not should_camera_run and camera is not None:
            camera.release()
            camera = None

            with frame_lock:
                latest_frame = None

        time.sleep(0.03)

threading.Thread(target=camera_reader, daemon=True).start()

@app.route("/")
def home():
    l = 0
    names, rolls, times = [], [], []
    if os.path.exists(attendance_file):
        df = pd.read_csv(attendance_file)
        names, rolls, times, l = df["Name"].tolist(), df["Roll"].tolist(), df["Time"].tolist(), len(df)
    
    # Use should_camera_run to tell the HTML if the camera is active
    return render_template("home.html", 
                           names=names, rolls=rolls, times=times, l=l, 
                           camera_on=should_camera_run, 
                           is_admin=session.get("admin", False))

@app.route("/start")
def start():
    global should_camera_run, attendance_active
    should_camera_run = True
    attendance_active = True
    time.sleep(1)
    return redirect(url_for("home"))

@app.route("/stop")
def stop():
    global should_camera_run, attendance_active, latest_frame
    should_camera_run = False
    attendance_active = False
    with frame_lock:
        latest_frame = None
    return redirect(url_for("home"))

def extract_faces(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return face_detector.detectMultiScale(gray, 1.3, 6)

def train_model():
    faces, labels = [], []
    model_path = "static/face_model.pkl"
    
    # Check if faces directory exists
    if not os.path.exists("static/faces"):
        if os.path.exists(model_path): os.remove(model_path)
        return

    # Get list of user folders
    user_folders = [f for f in os.listdir("static/faces") if os.path.isdir(os.path.join("static/faces", f))]
    
    # If no users, delete the model so camera shows "No Users Found"
    if not user_folders:
        if os.path.exists(model_path): os.remove(model_path)
        return

    for user in user_folders:
        path = f"static/faces/{user}"
        for img_name in os.listdir(path):
            image = cv2.imread(os.path.join(path, img_name))
            if image is None: continue
            image = cv2.resize(image, (50, 50))
            vec = image.ravel().astype("float32")
            vec /= np.linalg.norm(vec) + 1e-8
            faces.append(vec)
            labels.append(user)

    if faces:
        model = KNeighborsClassifier(n_neighbors=1, algorithm='ball_tree')
        model.fit(faces, labels)
        joblib.dump(model, model_path)
    else:
        if os.path.exists(model_path): os.remove(model_path)
def add_attendance(label):
    if "_" not in label: return False
    now = datetime.now()
    
    if label in last_attendance_time:
        time_diff = (now - last_attendance_time[label]).total_seconds()
        # If less than 1 hour, return False (indicates "Please Wait")
        if time_diff < 60:  # only 1 minute lock
            return False
            
    name, uid = label.split("_")
    with open(attendance_file, "a") as f:
        f.write(f"{name},{uid},{now.strftime('%H:%M:%S')}\n")
    
    last_attendance_time[label] = now
    return True
# ================== VIDEO FEED ==================
def gen_frames():
    global latest_frame, should_camera_run
    model = None
    model_mtime = None
    model_path = "static/face_model.pkl"
    frame_skip = 0

    while True:

        if not should_camera_run:
            offline_frame = np.zeros((480,640,3),dtype=np.uint8)
            cv2.putText(offline_frame,"SYSTEM OFFLINE",(160,240),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

            _,buf=cv2.imencode(".jpg",offline_frame)
            yield(b'--frame\r\n'
                  b'Content-Type: image/jpeg\r\n\r\n'+buf.tobytes()+b'\r\n')
            time.sleep(0.5)
            continue

        frame=None
        with frame_lock:
            if latest_frame is not None:
                frame=latest_frame.copy()

        if frame is None:
            time.sleep(0.1)
            continue

        # Load model only if changed
        if os.path.exists(model_path):
            try:
                mtime=os.path.getmtime(model_path)
                if model is None or mtime!=model_mtime:
                    model=joblib.load(model_path)
                    model_mtime=mtime
            except:
                model=None
        else:
            model=None

        # Frame skipping to reduce lag
        frame_skip+=1
        if frame_skip%3==0:
            faces=extract_faces(frame)
        else:
            faces=[]

        for(x,y,w,h) in faces:

            face_img=cv2.resize(frame[y:y+h,x:x+w],(50,50))
            vec=face_img.ravel().astype("float32")
            vec/=np.linalg.norm(vec)+1e-8

            if model is not None:
                try:
                    distances,indices=model.kneighbors([vec],n_neighbors=1)
                    dist=distances[0][0]
                    label=model.classes_[indices[0][0]]

                    if dist<=OWNER_DISTANCE_LIMIT:

                        if attendance_active:
                            success=add_attendance(label)

                            if success:
                                color=(0,255,0)
                                display_text=f"{label.replace('_',' ')} Marked"
                            else:
                                color=(0,255,255)
                                display_text="Already Marked (Wait)"
                        else:
                            color=(0,255,0)
                            display_text=label.replace('_',' ')
                    else:
                        color=(0,0,255)
                        display_text="Unknown Face"

                except:
                    color=(0,0,255)
                    display_text="Face Error"

            else:
                color=(255,255,255)
                display_text="No Users Found"

            cv2.rectangle(frame,(x,y),(x+w,y+h),color,2)
            cv2.putText(frame,display_text,(x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,0.8,color,2)

        _,buf=cv2.imencode(".jpg",frame)
        yield(b'--frame\r\n'
              b'Content-Type: image/jpeg\r\n\r\n'+buf.tobytes()+b'\r\n')

        time.sleep(0.06)
# Add this route to support your counter script in home.html
@app.route("/attendance_count")
def attendance_count():
    count = 0
    if os.path.exists(attendance_file):
        df = pd.read_csv(attendance_file)
        count = len(df)
    return jsonify({"count": count})
# ================== ROUTES =================
video_stream_active = False

@app.route("/video_feed")
def video_feed():
    global video_stream_active

    if video_stream_active:
        return "Stream already running"

    video_stream_active = True

    def generate():
        global video_stream_active
        try:
            for frame in gen_frames():
                yield frame
        finally:
            video_stream_active = False

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/add", methods=["POST"])
def add_user():
    if not session.get("admin"):
        return redirect(url_for("home"))
    
    # Check the flag to ensure the camera thread is actually running
    if not should_camera_run:
        return "Please start the camera first!", 400

    username = request.form["newusername"]
    userid = request.form["newuserid"]
    user_key = f"{username}_{userid}"
    folder = f"static/faces/{user_key}"
    os.makedirs(folder, exist_ok=True)
    capture_progress[user_key] = 0

    def take_photos(ukey, path):
        last_attendance_time.pop(ukey, None)
        count = 0
        while count < 20:
            # We only use the frame_lock to get a copy of the latest frame
            # This ensures we don't interfere with the gen_frames display
            img = None
            with frame_lock:
                if latest_frame is not None:
                    img = latest_frame.copy()
            
            if img is not None:
                faces = extract_faces(img)
                if len(faces) == 1:
                    x, y, w, h = faces[0]
                    # Crop the detected face and resize
                    face = cv2.resize(img[y:y+h, x:x+w], (50, 50))
                    cv2.imwrite(os.path.join(path, f"{count}.jpg"), face)
                    count += 1
                    capture_progress[ukey] = count
                    
                    # Small sleep to allow the user to adjust their head/pose
                    time.sleep(0.1) 
            
            # Tiny sleep to keep CPU usage low
            time.sleep(0.05)

        # Re-train the model immediately once the 20 photos are saved
        train_model()

    # Run the photo capture in a background thread so the UI doesn't freeze
    threading.Thread(target=take_photos, args=(user_key, folder), daemon=True).start()
    
    return render_template("capture_progress.html", user_key=user_key)
@app.route("/admin_panel")
def admin_panel():
    if not session.get("admin"): return redirect(url_for("login"))
    user_list = []
    if os.path.exists("static/faces"):
        for f in os.listdir("static/faces"):
            if "_" in f: user_list.append(f.split("_"))
    return render_template("admin_panel.html", users=user_list)

@app.route("/delete_user/<user_key>", methods=["POST"])
def delete_user(user_key):
    if not session.get("admin"): return redirect(url_for("home"))
    shutil.rmtree(f"static/faces/{user_key}", ignore_errors=True)
    train_model()
    return redirect(url_for("admin_panel"))

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST" and request.form.get("password") == "admin123":
        session["admin"] = True
        return redirect(url_for("home"))
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))

@app.route("/capture_progress/<user_key>")
def capture_progress_route(user_key):
    return jsonify({"progress": capture_progress.get(user_key, 0)})

if __name__ == "__main__":
    train_model()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)



# from flask import Flask, render_template, request, Response, session, redirect, url_for
# import cv2, os, pickle
# import numpy as np
# import pandas as pd
# from datetime import datetime
# import shutil
# from mediapipe.tasks.python import vision
# from mediapipe.tasks.python.core import base_options
# # from mediapipe.tasks.python.vision import TensorImage

# # ================= CONFIG =================
# MODEL_PATH = r"D:/Face_Recognise_Attendence/face_landmarker.task"
# if not os.path.exists(MODEL_PATH):
#     raise FileNotFoundError("❌ face_landmarker.task not found")

# # ================= MEDIAPIPE =================
# video_opts = vision.FaceLandmarkerOptions(
#     base_options=base_options.BaseOptions(model_asset_path=MODEL_PATH),
#     running_mode=vision.RunningMode.VIDEO,
#     num_faces=1
# )
# video_landmarker = vision.FaceLandmarker.create_from_options(video_opts)

# image_opts = vision.FaceLandmarkerOptions(
#     base_options=base_options.BaseOptions(model_asset_path=MODEL_PATH),
#     running_mode=vision.RunningMode.IMAGE,
#     num_faces=1
# )
# image_landmarker = vision.FaceLandmarker.create_from_options(image_opts)

# # ================= APP =================
# app = Flask(__name__)
# app.secret_key = "admin123"

# camera = None
# attendance_active = False
# adding_user = False

# frame_id = 0
# last_bbox = None
# last_label = None
# last_seen = 0
# beeped_today = set()

# known_embeddings = []
# known_labels = []

# # ================= DATE =================
# datetoday = datetime.today().strftime("%m_%d_%y")
# attendance_file = f"Attendance/Attendance-{datetoday}.csv"

# os.makedirs("Attendance", exist_ok=True)
# os.makedirs("static/faces", exist_ok=True)

# if not os.path.exists(attendance_file):
#     with open(attendance_file, "w") as f:
#         f.write("Name,Roll,Time\n")

# if os.path.exists(attendance_file):
#     df = pd.read_csv(attendance_file)
#     beeped_today = set(f"{n}_{r}" for n, r in zip(df.Name, df.Roll))

# # ================= HELPERS =================
# def beep():
#     try:
#         import winsound
#         winsound.Beep(1000, 200)
#     except:
#         pass

# def open_camera():
#     global camera
#     if camera is None:
#         camera = cv2.VideoCapture(0)
#         camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
#         camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# def release_camera():
#     global camera
#     if camera:
#         camera.release()
#         camera = None

# # ================= MODEL =================
# def train_model():
#     embeddings, labels = [], []

#     for user in os.listdir("static/faces"):
#         path = f"static/faces/{user}"
#         if not os.path.isdir(path):
#             continue

#         for img in os.listdir(path):
#             image = cv2.imread(f"{path}/{img}")
#             if image is None:
#                 continue

#             rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#             mp_img = vision.Image(
#                 image_format=vision.ImageFormat.SRGB,
#                 data=rgb
#             )

#             res = image_landmarker.detect(mp_img)
#             if not res.face_landmarks:
#                 continue

#             vec = []
#             for lm in res.face_landmarks[0].landmarks:
#                 vec.extend([lm.x, lm.y, lm.z])

#             embeddings.append(np.array(vec, dtype=np.float32))
#             labels.append(user)

#     with open("static/face_model.pkl", "wb") as f:
#         pickle.dump((embeddings, labels), f)

# def load_model():
#     global known_embeddings, known_labels
#     if os.path.exists("static/face_model.pkl"):
#         with open("static/face_model.pkl", "rb") as f:
#             known_embeddings, known_labels = pickle.load(f)
#     else:
#         known_embeddings, known_labels = [], []

# # ================= RECOGNITION =================
# def recognize_face(face_lms):
#     if not known_embeddings:
#         return None

#     vec = np.array(
#         [v for lm in face_lms.landmarks for v in (lm.x, lm.y, lm.z)],
#         dtype=np.float32
#     )
#     vec /= np.linalg.norm(vec)

#     embs = np.array([e / np.linalg.norm(e) for e in known_embeddings])
#     dist = np.linalg.norm(embs - vec, axis=1)

#     if dist.min() < 1.8:
#         return known_labels[np.argmin(dist)]
#     return None

# def add_attendance(label):
#     if label in beeped_today:
#         return

#     name, uid = label.split("_")
#     with open(attendance_file, "a") as f:
#         f.write(f"{name},{uid},{datetime.now().strftime('%H:%M:%S')}\n")

#     beep()
#     beeped_today.add(label)

# # ================= STREAM =================
# def gen_frames():
#     global frame_id, last_bbox, last_label, last_seen

#     while True:
#         if camera is None or not camera.isOpened():
#             blank = np.zeros((480, 640, 3), dtype=np.uint8)
#             cv2.putText(blank, "Camera Off", (180, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
#             _, buffer = cv2.imencode(".jpg", blank)
#             yield b"--frame\r\nContent-Type:image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
#             continue

#         ret, frame = camera.read()
#         if not ret:
#             continue

#         frame = cv2.resize(frame, (640, 480))
#         frame_id += 1

#         # ✅ Attendance recognition
#         if attendance_active and not adding_user and frame_id % 5 == 0:
#             rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#             mp_img = rgb  # RGB NumPy array works directly

#             result = video_landmarker.detect_for_video(mp_img, frame_id * 33)

#             if result.face_landmarks:
#                 lms = result.face_landmarks[0].landmarks
#                 xs = [int(p.x * 640) for p in lms]
#                 ys = [int(p.y * 480) for p in lms]

#                 last_bbox = (min(xs), min(ys), max(xs), max(ys))
#                 label = recognize_face(result.face_landmarks[0])
#                 last_label = label if label else "Unknown"
#                 last_seen = frame_id

#                 if label:
#                     add_attendance(label)

#         # ✅ Draw last recognized face box
#         if last_bbox and frame_id - last_seen < 30:
#             x1, y1, x2, y2 = last_bbox
#             color = (0, 255, 0) if last_label not in beeped_today else (0, 0, 255)
#             if last_label == "Unknown":
#                 color = (0, 0, 255)

#             cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
#             cv2.putText(frame, last_label, (x1, y1 - 10),
#                         cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

#         _, buffer = cv2.imencode(".jpg", frame)
#         yield b"--frame\r\nContent-Type:image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"



# def extract_attendance():
#     if not os.path.exists(attendance_file):
#         return [], [], [], 0

#     df = pd.read_csv(attendance_file)
#     if df.empty:
#         return [], [], [], 0

#     return (
#         df["Name"].tolist(),
#         df["Roll"].tolist(),
#         df["Time"].tolist(),
#         len(df)
#     )

# # ================= ROUTES =================
# @app.route("/")
# def home():
#     names, rolls, times, l = extract_attendance()

#     users = os.listdir("static/faces") if os.path.exists("static/faces") else []

#     return render_template(
#         "home.html",
#         names=names,
#         rolls=rolls,
#         times=times,
#         l=l,
#         users=users,
#         totalreg=len(users),
#         camera_on=camera is not None and camera.isOpened(),
#         is_admin=session.get("admin", False)
#     )   


# @app.route("/video_feed")
# def video_feed():
#     return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")
# @app.route("/delete_user/<username>")
# def delete_user(username):
#     if not session.get("admin"):
#         return redirect(url_for("login"))

#     path = f"static/faces/{username}"
#     if os.path.exists(path):
#         shutil.rmtree(path)

#     train_model()
#     load_model()

#     return redirect(url_for("home"))

# @app.route("/start")
# def start():
#     global attendance_active
#     open_camera()      # camera starts ONLY here
#     attendance_active = True
#     return redirect(url_for("home"))

# @app.route("/stop")
# def stop():
#     global attendance_active, last_bbox, last_label

#     attendance_active = False
#     last_bbox = None
#     last_label = None

#     beeped_today.clear()
#     release_camera()  # 🔥 HARD STOP CAMERA

#     return redirect(url_for("home"))
# @app.route("/login", methods=["GET", "POST"])
# def login():
#     if request.method == "POST":
#         if request.form.get("password") == "admin123":
#             session["admin"] = True
#             return redirect(url_for("home"))
#     return render_template("login.html")


# @app.route("/logout")
# def logout():
#     session.clear()
#     release_camera()
#     return redirect(url_for("home"))

# @app.route("/add", methods=["POST"])
# def add_user():
#     global adding_user

#     # 🔐 Admin check
#     if not session.get("admin"):
#         return redirect(url_for("login"))

#     adding_user = True
#     open_camera()

#     username = request.form.get("newusername")
#     userid = request.form.get("newuserid")

#     if not username or not userid:
#         adding_user = False
#         return redirect(url_for("home"))

#     folder = f"static/faces/{username}_{userid}"
#     os.makedirs(folder, exist_ok=True)

#     saved = 0
#     attempts = 0

#     while saved < 5 and attempts < 50:
#         attempts += 1
#         ret, frame = camera.read()
#         if not ret:
#             continue

#         rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         mp_img = vision.Image(
#             image_format=vision.ImageFormat.SRGB,
#             data=rgb
#         )

#         res = image_landmarker.detect(mp_img)
#         if not res.face_landmarks:
#             continue

#         lms = res.face_landmarks[0].landmarks
#         xs = [int(p.x * 640) for p in lms]
#         ys = [int(p.y * 480) for p in lms]

#         x1, x2 = max(min(xs), 0), min(max(xs), 640)
#         y1, y2 = max(min(ys), 0), min(max(ys), 480)

#         face = frame[y1:y2, x1:x2]
#         if face.size == 0:
#             continue

#         face = cv2.resize(face, (200, 200))
#         cv2.imwrite(f"{folder}/{saved}.jpg", face)
#         saved += 1

#     # retrain model after adding new user
#     train_model()
#     load_model()
#     adding_user = False

#     return redirect(url_for("home"))


# # ================= RUN =================
# if __name__ == "__main__":
#     load_model()
#     app.run(debug=True, threaded=True)
