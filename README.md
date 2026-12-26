# BoxSight — Live Camera Object, Face, Hand & Finger Detector

Direct camera detection that draws rectangular bounding boxes with labels at the top edge for everything in frame — your **Human Face**, **Hands**, **Pointing Fingers**, and everyday objects like **Uno cards**, **pens**, **pencils**, **phones**, **mugs**, and **notebooks**.

## Open Camera Live (GitHub Pages)

This repository includes a **GitHub Pages** workflow (`.github/workflows/deploy-pages.yml`) that publishes the browser camera directly from GitHub — no server or terminal needed:

1. Push / sync this repository to GitHub.
2. In your GitHub repository, go to **Settings → Pages → Build and deployment → Source** and choose **GitHub Actions**.
3. Wait for the **Deploy Live Camera to GitHub Pages** workflow to finish (takes ~1 minute).
4. Open your live camera URL:
   `https://<your-username>.github.io/<your-repo-name>/`

> **What works on GitHub Pages vs. Python locally?**
> - **GitHub Pages (browser button):** Runs **Human Face**, **Hand**, and **Pointing Finger** tracking live in the browser at full frame rate using MediaPipe (no backend or API key required).
> - **Python (`python_project/detect.py`):** Opens your native desktop webcam window directly from the terminal and runs **unlimited continuous object detection** (Uno card, pen, pencil, phone, cup, etc.) via **YOLO-World**, plus **Human Face**, **Hand**, and **Pointing Finger** tracking.

---

## Option 1: Run Directly in Terminal (Python)

Just like a standalone OpenCV webcam script — run it, your camera opens immediately, and boxes appear continuously with zero clicks.

```bash
cd python_project
pip install -r requirements.txt
python detect.py
```

- Press **`q`** to close the camera window.
- To detect extra custom items, edit the `OBJECTS` list at the top of `python_project/detect.py`.
- On Python 3.12 or earlier, MediaPipe handles face, hand, and pointing finger tracking. On Python 3.13+, OpenCV Haar Cascade automatically handles human face detection.

---

## Option 2: Run the Full Web App Locally (with Open-Vocabulary Object Scanning)

```bash
npm install
```

Set `GEMINI_API_KEY` in a `.env` file (see `.env.example`), then run:

```bash
npm run dev
```

Open `http://localhost:3000` in your browser to launch the direct full-screen camera view with both live on-device **Face / Hand / Finger** tracking and automatic motion-gated object labeling.

---

## Repository Structure

```text
.
├── python_project/
│   ├── detect.py          # Standalone terminal webcam script (YOLO-World + Face/Hand/Finger)
│   ├── requirements.txt   # Python dependencies
│   ├── README.md          # Python quickstart
│   └── .gitignore
├── .github/workflows/
│   └── deploy-pages.yml   # Auto-deploys live camera to GitHub Pages on push to main
├── src/                   # Full-screen browser camera app (React + MediaPipe Tasks Vision)
├── server.ts              # Express backend for /api/detect (optional open-vocabulary scanning)
└── README.md
```
