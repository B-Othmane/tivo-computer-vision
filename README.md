# TIVO Computer Vision

**English** | [Français](README.fr.md)

A solo computer vision project by **Othmane Bouhddar** at ISGA. It combines a calibrated parking-image analysis with a local webcam prototype for testing event rules.

![Synthetic parking demo with six free spaces marked in green](examples/parking-demo.png)

Open the [coursework notebook](notebooks/mini_projet_tivo.ipynb) in Jupyter after installing the dependencies below. Its default cells use the bundled [synthetic parking image](examples/parking-input.png) and [stall coordinates](examples/demo_places.txt), then run the session simulation. The coursework image can be supplied as `parking.jpg` in the repository root if you have an authorized copy.

## Run the demos

Tested with Python 3.13. From the repository root, create an environment and install the parking dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python parking.py
python surveillance.py --test
```

- **Parking** generates a fictional scene with 12 marked stalls, reports **6 occupied and 6 free**, and saves annotated images under `resultats/parking/`. The colored masks identify two red cars, two white cars, and one black car. A blue car contributes to occupancy only.
- **Session rules** uses scripted observations to record three events and end the session at its configured limit. The CSV log is written to `resultats/surveillance/`. The simulation also runs on its own with Python's standard library.

## Parking method

[parking.py](parking.py) separates the parking area from its surroundings with a polygon mask, rotates the scene to align the stalls, and checks local contrast and saturation around each manually marked center. HSV masks isolate red, white, and black vehicles. The public version generates the scene used in the preview, so the demo works without the coursework photo.

The calibration is specific to the coursework layout. With an authorized copy of the original 835 × 556 image, you can run the same analysis using the included [stall coordinates](examples/coursework_places.txt).

```bash
python parking.py --image /path/to/parking.jpg --places examples/coursework_places.txt
```

## Optional webcam prototype

[surveillance.py](surveillance.py) uses YOLO11 to count people and MediaPipe Face Landmarker to estimate head orientation relative to a reference frame. A sustained deviation triggers a reminder and one CSV event. The script saves event metadata such as the time, rule, and counter. It processes camera frames in memory.

For a voluntary local demo, create a separate environment and obtain the model assets from the [YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/) and [Face Landmarker documentation](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python). This environment uses the OpenCV contrib package. The requirements file installs the other runtime packages explicitly so the Ultralytics wheel can use the same `cv2` binding.

```bash
python -m venv .venv-webcam
source .venv-webcam/bin/activate
python -m pip install -r requirements-webcam.txt
python -m pip install --no-deps ultralytics==8.4.222
python surveillance.py --webcam \
  --modele-yolo /path/to/yolo11n.pt \
  --modele-visage /path/to/face_landmarker.task
```

The live demo needs a desktop environment, a webcam, and camera permission. Face the screen and press **C** to calibrate. Press **Q** or **Esc** to exit. The orientation thresholds are illustrative and sensitive to framing and lighting.
