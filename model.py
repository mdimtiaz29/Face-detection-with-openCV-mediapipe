import os
import cv2
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier

MODEL_PATH = "model.pkl"

# ---- Utility: extract face crop -> small grayscale vector (embedding) ----
def crop_face_and_embed(bgr_image, detection):
    h, w = bgr_image.shape[:2]
    bbox = detection.location_data.relative_bounding_box
    x1 = int(max(0, bbox.xmin * w))
    y1 = int(max(0, bbox.ymin * h))
    x2 = int(min(w, (bbox.xmin + bbox.width) * w))
    y2 = int(min(h, (bbox.ymin + bbox.height) * h))
    if x2 <= x1 or y2 <= y1:
        return None
    face = bgr_image[y1:y2, x1:x2]
    face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    face = cv2.resize(face, (32,32), interpolation=cv2.INTER_AREA)
    emb = face.flatten().astype(np.float32) / 255.0
    return emb

def extract_embedding_for_image(stream_or_bytes):
    # accepts a file-like stream (werkzeug FileStorage.stream)
    import mediapipe as mp
    mp_face = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
    # read image from stream into numpy BGR
    data = stream_or_bytes.read()
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    results = mp_face.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not results.detections:
        return None
    emb = crop_face_and_embed(img, results.detections[0])
    return emb

# ---- Load model helpers ----
def load_model_if_exists():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

def predict_with_model(clf, emb):
    # returns label and confidence (max probability)
    proba = clf.predict_proba([emb])[0]
    idx = np.argmax(proba)
    label = clf.classes_[idx]
    conf = float(proba[idx])
    return label, conf

# ---- Training function used in background ----
def train_model_background(dataset_dir, progress_callback=None):

    import mediapipe as mp

    print("TRAINING STARTED")

    try:
        # ✅ Create MediaPipe once
        mp_face = mp.solutions.face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=0.3
        )

        X, y = [], []

        # ✅ check dataset
        if not os.path.exists(dataset_dir):
            print("Dataset folder not found")
            return

        student_dirs = [
            d for d in os.listdir(dataset_dir)
            if os.path.isdir(os.path.join(dataset_dir, d))
        ]

        if len(student_dirs) == 0:
            print("No student folders found")
            return

        print("Students found:", student_dirs)

        total_students = len(student_dirs)

        for i, sid in enumerate(student_dirs):

            folder = os.path.join(dataset_dir, sid)

            files = [
                f for f in os.listdir(folder)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]

            print(f"\nStudent {sid}, images: {len(files)}")

            for path_file in files:

                path = os.path.join(folder, path_file)

                img = cv2.imread(path)

                if img is None:
                    print("Failed to read:", path)
                    continue

                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                results = mp_face.process(rgb)

                if not results.detections:
                    print("No face detected:", path)
                    continue

                emb = crop_face_and_embed(img, results.detections[0])

                if emb is None:
                    print("Embedding failed:", path)
                    continue

                X.append(emb)
                y.append(int(sid))

            # progress update
            if progress_callback:
                pct = int(((i + 1) / total_students) * 80)
                progress_callback(pct, f"Processed {i+1}/{total_students}")

        print("\nTOTAL SAMPLES:", len(X))

        # ❌ FIX: stronger debug
        if len(X) < 5:
            print("NOT ENOUGH FACE DATA FOR TRAINING")
            if progress_callback:
                progress_callback(0, "Not enough face data")
            return

        X = np.array(X)
        y = np.array(y)

        print("Training model...")

        if progress_callback:
            progress_callback(85, "Training model...")

        clf = RandomForestClassifier(
            n_estimators=150,
            random_state=42
        )

        clf.fit(X, y)

        print("Saving model...")

        with open(MODEL_PATH, "wb") as f:
            pickle.dump(clf, f)

        print("MODEL SAVED")

        if progress_callback:
            progress_callback(100, "Training completed")

    except Exception as e:
        print("TRAINING ERROR:", str(e))

        if progress_callback:
            progress_callback(0, f"Error: {str(e)}")

    import mediapipe as mp

    print("TRAINING STARTED")

    try:

        mp_face = mp.solutions.face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=0.3
        )

        X = []
        y = []

        student_dirs = [
            d for d in os.listdir(dataset_dir)
            if os.path.isdir(os.path.join(dataset_dir, d))
        ]

        print("Student folders found:", student_dirs)

        total_students = max(1, len(student_dirs))
        processed = 0

        for sid in student_dirs:

            folder = os.path.join(dataset_dir, sid)

            files = [
                f for f in os.listdir(folder)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]

            print(f"\nProcessing student {sid}")
            print("Files:", files)

            for fn in files:

                path = os.path.join(folder, fn)

                print("Reading:", path)

                img = cv2.imread(path)

                if img is None:
                    print("Image load failed")
                    continue

                try:

                    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                    results = mp_face.process(rgb)

                    if not results.detections:
                        print("No face detected")
                        continue

                    emb = crop_face_and_embed(img, results.detections[0])

                    if emb is None:
                        print("Embedding failed")
                        continue

                    X.append(emb)
                    y.append(int(sid))

                    print("Face embedding added")

                except Exception as e:
                    print("Image processing error:", str(e))

            processed += 1

            if progress_callback:
                pct = int((processed / total_students) * 80)

                progress_callback(
                    pct,
                    f"Processed {processed}/{total_students} students"
                )

        print("\nTOTAL EMBEDDINGS:", len(X))

        if len(X) == 0:

            print("NO TRAINING DATA FOUND")

            if progress_callback:
                progress_callback(0, "No face data found")

            return

        X = np.stack(X)
        y = np.array(y)

        print("TRAINING RANDOM FOREST")

        if progress_callback:
            progress_callback(85, "Training model...")

        clf = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )

        clf.fit(X, y)

        print("SAVING MODEL")

        with open(MODEL_PATH, "wb") as f:
            pickle.dump(clf, f)

        if os.path.exists(MODEL_PATH):
            print("MODEL SAVED SUCCESSFULLY")
        else:
            print("MODEL SAVE FAILED")

        if progress_callback:
            progress_callback(100, "Training complete")

    except Exception as e:

        print("TRAINING ERROR:", str(e))

        if progress_callback:
            progress_callback(0, f"Error: {str(e)}")