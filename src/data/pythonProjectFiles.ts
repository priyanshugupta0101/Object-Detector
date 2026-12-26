export interface PythonFileSpec {
  path: string;
  language: 'python' | 'text' | 'markdown';
  content: string;
}

export const PYTHON_PROJECT_FILES: PythonFileSpec[] = [
  {
    path: 'detect.py',
    language: 'python',
    content: `"""Direct continuous webcam detector for objects, human face, hands, and pointing fingers.

Run from terminal:
    python detect.py

Hold any object (Uno card, pen, pencil, phone, cup, etc.), show your hand, or point
a finger directly in front of the webcam. Rectangular boxes with labels at the top
appear continuously with zero clicks. Press 'q' to quit.
"""

import math
import cv2
from ultralytics import YOLO

# Objects to look for (edit freely — YOLO-World detects these exact custom names)
OBJECTS = [
    "person",
    "uno card",
    "playing card",
    "card",
    "pen",
    "pencil",
    "marker",
    "highlighter",
    "eraser",
    "notebook",
    "book",
    "smartphone",
    "coffee mug",
    "cup",
    "water bottle",
    "glasses",
    "scissors",
    "headphones",
    "earbuds",
    "charger",
    "watch",
    "keys",
    "wallet",
    "remote",
    "laptop",
    "mouse",
    "keyboard",
]

CONFIDENCE = 0.25
IMAGE_SIZE = 480
DETECT_EVERY_N_FRAMES = 2
CAMERA_INDEX = 0

# Colors (BGR format for OpenCV)
COLOR_FACE = (6, 119, 217)     # Amber
COLOR_PERSON = (235, 99, 37)   # Blue
COLOR_HAND = (199, 132, 2)     # Sky blue
COLOR_FINGER = (72, 29, 225)   # Crimson
COLOR_OBJECT = (75, 160, 16)   # Green


def dist(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def box_from_landmarks(points, w, h, pad_x=10, pad_y=12):
    xs = [int(p.x * w) for p in points]
    ys = [int(p.y * h) for p in points]
    return (
        max(0, min(xs) - pad_x),
        max(0, min(ys) - pad_y),
        min(w - 1, max(xs) + pad_x),
        min(h - 1, max(ys) + pad_y),
    )


def finger_extended(lm, pip_i, dip_i, tip_i):
    wrist = lm[0]
    return dist(wrist, lm[tip_i]) > dist(wrist, lm[pip_i]) * 1.18 and dist(wrist, lm[tip_i]) > dist(wrist, lm[dip_i]) * 1.04


def thumb_extended(lm):
    pinky_mcp = lm[17]
    return dist(pinky_mcp, lm[4]) > dist(pinky_mcp, lm[3]) * 1.12 and dist(pinky_mcp, lm[4]) > dist(pinky_mcp, lm[2]) * 1.18


def draw_box(frame, x1, y1, x2, y2, label, color):
    """Draw a crisp rectangular box with the label placed at the top."""
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.58
    (tw, th), _ = cv2.getTextSize(label, font, scale, 2)
    pad = 6
    top = y1 - th - pad * 2
    if top < 0:
        top = y1

    cv2.rectangle(frame, (x1, top), (min(w - 1, x1 + tw + pad * 2), top + th + pad * 2), color, -1)
    cv2.putText(frame, label, (x1 + pad, top + th + pad - 2), font, scale, (255, 255, 255), 2, cv2.LINE_AA)


def load_face_and_hand_detectors():
    face_backend = "haar"
    face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    hand_detector = None

    try:
        import mediapipe as mp

        face_backend = "mediapipe"
        face_detector = mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.5)
        hand_detector = mp.solutions.hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    except Exception:
        pass

    return face_backend, face_detector, hand_detector


def detect_faces(frame, backend, detector):
    h, w = frame.shape[:2]
    faces = []
    if backend == "mediapipe":
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = detector.process(rgb)
        if result.detections:
            for det in result.detections:
                box = det.location_data.relative_bounding_box
                score = float(det.score[0]) if det.score else 0.9
                faces.append((
                    int(box.xmin * w),
                    int(box.ymin * h),
                    int((box.xmin + box.width) * w),
                    int((box.ymin + box.height) * h),
                    score,
                ))
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for (x, y, fw, fh) in detector.detectMultiScale(gray, 1.15, 5, minSize=(48, 48)):
            faces.append((int(x), int(y), int(x + fw), int(y + fh), 0.90))
    return faces


def detect_hands_and_fingers(frame, hand_detector):
    if hand_detector is None:
        return []

    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hand_detector.process(rgb)
    items = []

    if not result.multi_hand_landmarks:
        return items

    for hand_lm in result.multi_hand_landmarks:
        lm = hand_lm.landmark
        hx1, hy1, hx2, hy2 = box_from_landmarks(lm, w, h, pad_x=14, pad_y=16)
        items.append((hx1, hy1, hx2, hy2, "Hand", COLOR_HAND))

        extended = []
        if finger_extended(lm, 6, 7, 8):
            extended.append(("Index Finger", [lm[5], lm[6], lm[7], lm[8]]))
        if finger_extended(lm, 10, 11, 12):
            extended.append(("Middle Finger", [lm[9], lm[10], lm[11], lm[12]]))
        if finger_extended(lm, 14, 15, 16):
            extended.append(("Ring Finger", [lm[13], lm[14], lm[15], lm[16]]))
        if finger_extended(lm, 18, 19, 20):
            extended.append(("Pinky Finger", [lm[17], lm[18], lm[19], lm[20]]))

        if len(extended) == 1 and extended[0][0] == "Index Finger":
            fx1, fy1, fx2, fy2 = box_from_landmarks(extended[0][1], w, h, pad_x=10, pad_y=12)
            items.append((fx1, fy1, fx2, fy2, "Pointing Finger", COLOR_FINGER))
        elif len(extended) == 1:
            fx1, fy1, fx2, fy2 = box_from_landmarks(extended[0][1], w, h, pad_x=10, pad_y=12)
            items.append((fx1, fy1, fx2, fy2, extended[0][0], COLOR_FINGER))
        elif len(extended) == 0 and thumb_extended(lm):
            fx1, fy1, fx2, fy2 = box_from_landmarks([lm[2], lm[3], lm[4]], w, h, pad_x=10, pad_y=12)
            items.append((fx1, fy1, fx2, fy2, "Thumb", COLOR_FINGER))
        elif len(extended) == 2:
            for name, pts in extended:
                fx1, fy1, fx2, fy2 = box_from_landmarks(pts, w, h, pad_x=8, pad_y=10)
                items.append((fx1, fy1, fx2, fy2, name, COLOR_FINGER))

    return items


def main():
    model = YOLO("yolov8s-worldv2.pt")
    model.set_classes(OBJECTS)

    face_backend, face_detector, hand_detector = load_face_and_hand_detectors()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions.")

    print("Camera running continuously. Press 'q' to quit.")

    frame_idx = 0
    last_objects = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            frame_idx += 1

            # 1. Continuous object detection (every Nth frame for smooth FPS)
            if frame_idx % DETECT_EVERY_N_FRAMES == 1:
                results = model.predict(frame, conf=CONFIDENCE, imgsz=IMAGE_SIZE, verbose=False)
                last_objects = []
                for result in results:
                    for box in result.boxes:
                        cls_id = int(box.cls[0].item())
                        name = str(result.names[cls_id]).title()
                        score = float(box.conf[0].item())
                        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                        color = COLOR_PERSON if name.lower() == "person" else COLOR_OBJECT
                        last_objects.append((x1, y1, x2, y2, f"{name} {int(score * 100)}%", color))

            for (x1, y1, x2, y2, label, color) in last_objects:
                draw_box(frame, x1, y1, x2, y2, label, color)

            # 2. Continuous human face detection
            for (x1, y1, x2, y2, score) in detect_faces(frame, face_backend, face_detector):
                draw_box(frame, x1, y1, x2, y2, f"Human Face {int(score * 100)}%", COLOR_FACE)

            # 3. Continuous hand & pointing finger detection
            for (x1, y1, x2, y2, label, color) in detect_hands_and_fingers(frame, hand_detector):
                draw_box(frame, x1, y1, x2, y2, label, color)

            cv2.imshow("Object, Face, Hand & Finger Detector (press Q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        if face_backend == "mediapipe":
            face_detector.close()
        if hand_detector is not None:
            hand_detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
`,
  },
  {
    path: 'requirements.txt',
    language: 'text',
    content: `opencv-python>=4.9.0
ultralytics>=8.3.0
mediapipe>=0.10.14; python_version < "3.13"
`,
  },
  {
    path: 'README.md',
    language: 'markdown',
    content: `# Camera Object, Face, Hand & Finger Detector (Python)

Direct continuous terminal webcam script — run it, your camera opens, and every object you bring into frame (Uno card, pen, pencil, phone, cup, etc.), your **Human Face**, your **Hand**, and a **Pointing Finger** each get a rectangular box with its name at the top.

## Run

\`\`\`bash
pip install -r requirements.txt
python detect.py
\`\`\`

Press **\`q\`** to close the camera.

## Push to GitHub

\`\`\`bash
git init
git add .
git commit -m "Continuous camera object, face, hand, and finger detector"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
\`\`\`

To detect extra objects, edit the \`OBJECTS\` list at the top of \`detect.py\`.
`,
  },
  {
    path: '.gitignore',
    language: 'text',
    content: `__pycache__/
*.py[cod]
.venv/
venv/
*.pt
*.onnx
.DS_Store
`,
  },
];
