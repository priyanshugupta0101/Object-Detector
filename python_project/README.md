# Camera Object & Face Detector (Python)

Direct terminal webcam script — run it, your camera opens, and every object you bring into frame (pencil, phone, cup, notebook, etc.) plus your human face gets a rectangular box with its name at the top.

## Run

```bash
pip install -r requirements.txt
python detect.py
```

Press **`q`** to close the camera.

## Push to GitHub

```bash
git init
git add .
git commit -m "Camera object and face detector"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

To detect extra objects, just edit the `OBJECTS` list at the top of `detect.py`.
