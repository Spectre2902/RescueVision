# RescueVision

**Camera-based crash detection and injury triage for cars.** A dashcam model spots the collision, in-cabin checks look for visible blood and an unresponsive occupant, and the system raises a prioritised emergency alert.

RescueVision started as our team's submission to **i.mobilothon 4.0** (Nov 2024) by Riva Parvez and Diva Gupta. In Jan 2027 I rebuilt it: retrained the models properly, measured them honestly, connected them into one pipeline and added an in-car dashboard replay.

- **Crash detector:** YOLO11s fine-tuned on dashcam frames. Test mAP50 **0.61**, up from 0.26.
- **Blood detector:** U-Net segmentation. Test F1 **0.88**, against 0.64 for the original colour check, and it doesn't flag a red umbrella.
- **Unconsciousness check:** eyes closed or head slumped, from face landmarks.
- **Pipeline and dashboard:** crash → occupant checks → triage level → alert, replayed on an in-car style screen.

**Live demo:** [rescuevision-demo.netlify.app](https://rescuevision-demo.netlify.app), a dashboard replay of three real pipeline runs.

<p align="center"><img src="docs/dashboard.png" alt="RescueVision dashboard replaying a crash" width="900"></p>

---

## Why

After a road crash, help is often delayed because someone has to notice and report it. Responders also arrive without knowing how badly people are hurt. RescueVision aims to:

1. detect the crash automatically from the vehicle's own camera,
2. check the occupants straight away for visible bleeding and unresponsiveness, and
3. send an alert with a severity level, so the most serious cases are handled first.

---

## How it works

```mermaid
flowchart LR
    subgraph Vehicle cameras
        F[Front dashcam]
        C[In-cabin camera]
    end
    F --> Y["Crash detector<br/>YOLO11s + 3-of-5 frame filter"]
    Y -- crash confirmed --> G{Start occupant checks}
    C --> G
    G --> B["Blood segmentation<br/>U-Net (ResNet18)"]
    G --> U["Unconsciousness<br/>face landmarks: EAR, PERCLOS, head pose"]
    B --> T["Triage rules<br/>level 0-3"]
    U --> T
    T --> A["alert.json + snapshots<br/>(webhook optional)"]
    A --> D[In-car dashboard:<br/>alarm, 10 s cancel, alert sent]
```

1. **Crash detection (every dashcam frame).** YOLO11s looks for an accident. A crash only counts once it's detected in 3 of 5 consecutive frames, which removes single-frame flickers. That gives the crash time.
2. **Occupant checks (only after a crash).** The in-cabin feed is analysed for the next 15 s:
   - **Blood:** a U-Net marks blood pixels, about 2 frames per second. The output is blood coverage as a % of the frame.
   - **Unconsciousness:** MediaPipe face landmarks feed eye-aspect-ratio, PERCLOS and head-pose scoring, about 10 frames per second. It flags eyes closed for more than 2 s or a slumped head, and also records when no face is visible.
3. **Triage:**

   | Level | Meaning |
   |---|---|
   | 0 | No crash |
   | 1 | Crash, no injury signs |
   | 2 | Crash plus one sign (blood *or* unresponsive), or the occupant's face isn't visible |
   | 3 | Crash plus visible blood **and** an unresponsive occupant |

4. **Alert.** The pipeline writes `alert.json` (crash time and confidence, occupant findings, triage, location if given) plus crash and blood snapshots, and can POST it to a webhook.
5. **Dashboard.** An in-car style screen replays the run: feeds, flags, a 10-second alarm countdown the driver can cancel, then the alert being sent.

The target is software running on the car's own computer (for example an NVIDIA Jetson). The models are small (YOLO11s with 9.4M parameters, a U-Net with a ResNet18 encoder) and export to ONNX. Everything runs on recorded video for now. No hardware is needed to try it.

---

## Results

All numbers are on held-out **test** splits the models never trained on.

### Crash detector: YOLO11s (pretrained), fine-tuned

| | Original (YOLOv8s from scratch, val split) | **Rebuilt (YOLO11s pretrained, test split)** |
|---|---|---|
| mAP50 | 0.26 | **0.61** |
| mAP50-95 | – | 0.26 |
| Precision | 0.47 | 0.55 |
| Recall | 0.52 | **0.74** |
| F1 | – | 0.63 |

The test split has 157 images, 91 of them with no accident, so false alarms are measured too. Training stopped early at epoch 44 and kept the best epoch, 24. It took about 16 minutes on a free Colab T4. The original run was evaluated on the validation split only; the rebuilt model scores 0.53 mAP50 on validation.

### Blood detector: U-Net segmentation vs colour check

| Test set (167 images: 79 blood, 88 normal) | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Red-pixel colour check (original approach, fixed) | 0.48 | 0.98 | 0.64 | 0.40 |
| **U-Net** | **0.96** | **0.81** | **0.88** | **0.91** |

- The U-Net made **3 false alarms out of 88** normal images. The colour check made 83.
- It caught **93.5%** of 201 extra blood images that had no outlines and were never used in training.
- Pixel level, on test blood images: IoU 0.37, Dice 0.54.
- The **red umbrella test**: U-Net says no blood (0.0%), while the colour check says blood.

### The shortcut finding

The original blood classifier reported 88–94% validation accuracy. Before retraining, I checked whether the label could be predicted **without looking at the image content**. A 3-level decision tree given only each image's **width, height, aspect ratio and file size** scored **100%**.

Every blood image in the dataset is a 1920×1080 film frame or phone screenshot, and every normal image is a 640×480 COCO photo. So the old accuracy didn't show the model had learned what blood looks like. The rebuild addresses this in three ways:

- It resizes every image to the same size and trains on random square crops.
- It trains **pixel-level segmentation**, using the non-blood parts of the same frame as negatives, instead of whole-image classification.
- It keeps near-duplicate screenshots together when splitting (perceptual hashing), and compares against a simple baseline.

---

## Limitations

- **Crash false positives on dense traffic.** Traffic jams and two-wheelers carrying several riders can look like collisions in a single frame, and these persist over time, so the frame filter doesn't remove them. The fix is hard-negative training data (Indian traffic, crowded junctions) and motion or accelerometer cues. I don't have that data yet.
- **Faces hidden by injury.** The unconsciousness check needs a visible face. On the demo image, where the face is covered in blood and turned sideways, no face is detected. The pipeline reports "face not visible", but body-pose analysis would be more robust exactly when it matters.
- **No real in-cabin data.** The blood data comes from films, screenshots and COCO, not in-cabin cameras (IR, wide-angle, low light). Expect a drop on real footage. Image-level blood numbers are still somewhat optimistic because positives and negatives come from different sources.
- **Blood coverage isn't clinical severity,** and the triage levels are simple rules for a prototype, not medical advice.
- **Alerts are simulated.** The pipeline writes a file or calls a webhook; it doesn't contact emergency services. GPS is only included if passed in.
- **The rear camera** in the dashboard is a placeholder.

---

## Try it

### 1. Dashboard (no GPU, no setup)

Open the hosted version at **[rescuevision-demo.netlify.app](https://rescuevision-demo.netlify.app)**, or run it locally:

```bash
cd dashboard
python -m http.server 8000
# open http://localhost:8000
```

Three recorded runs are included in `dashboard/data/`. Pick one from **Replay** and press Play. See [`dashboard/README.md`](dashboard/README.md).

### 2. Retrain the models (free Colab, T4 GPU)

| Notebook | What it does |
|---|---|
| [Crash detector](https://colab.research.google.com/github/Spectre2902/RescueVision/blob/main/DashCam%20Collision%20Detection/train_colab.ipynb) | YOLO11s fine-tuning, leakage check, test metrics, video demo with frame filter |
| [Blood detector](https://colab.research.google.com/github/Spectre2902/RescueVision/blob/main/incabin_blood%20detection/train_blood_colab.ipynb) | Data audit (shortcut probe), grouped split, colour baseline, U-Net training, error analysis, red-object check |
| [Full pipeline](https://colab.research.google.com/github/Spectre2902/RescueVision/blob/main/rescuevision_pipeline_colab.ipynb) | Runs both models end to end and packages results for the dashboard |

The notebooks read datasets from and save weights to Google Drive (`MyDrive/ml_projects` by default). See **Data** below.

### 3. Pipeline from the command line

```bash
pip install ultralytics segmentation-models-pytorch mediapipe opencv-python
python pipeline/rescuevision.py \
  --dashcam crash.mp4 --cabin cabin.mp4 \
  --crash-weights best.pt \
  --blood-weights unet_resnet18_best_fp16.pt --blood-metrics test_metrics.json \
  --out rescuevision_out
```

Optional flags: `--synced` (the cabin video shares the dashcam timeline), `--lat/--lon`, `--webhook URL`, `--crash-conf`, `--window`. The output is `alert.json`, `timeline.json`, browser-playable `front.mp4` and `cabin.mp4`, and snapshots.

---

## Repository layout

```
DashCam Collision Detection/   crash detector: Colab training notebook (+ original notebook)
incabin_blood detection/       blood detector: Colab training notebook (+ original CNN code)
faint_detection/               unconsciousness check (Driver-State-Detection, MIT)
pipeline/rescuevision.py       end-to-end pipeline: crash -> occupant checks -> triage -> alert
rescuevision_pipeline_colab.ipynb
dashboard/                     static in-car dashboard replay (HTML/CSS/JS) + demo runs
images and videos/             example images used in tests
```

## Data

Datasets and weights are not stored in git.

- **Crash:** "Accident Detection Model" from [Roboflow Universe](https://universe.roboflow.com/object-detection/accident-detection-model) (CC BY 4.0, single class `Accident`; 947 train / 154 val / 157 test images). The notebook can download it with your own Roboflow API key.
- **Blood:** 758 blood images (554 with polygon outlines in VGG Image Annotator format) and 622 normal images. The source is being confirmed and will be credited here.

## Roadmap

- Hard-negative mining for dense traffic, with a false-alarm rate on a held-out hard-negative set
- Simulated accelerometer / IMU input (phone sensor logs) fused with vision to confirm impacts
- Body-pose and motion checks for unconsciousness when the face isn't visible
- Rear camera feed; ONNX / TensorRT benchmarks for edge devices (Jetson)
- Real alert delivery (trusted contacts) and cloud footage retention

## Credits

- Unconsciousness detection uses [Driver-State-Detection](https://github.com/e-candeloro/Driver-State-Detection) by Ettore Candeloro (MIT, see `faint_detection/LICENSE`) with [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache 2.0).
- Crash dataset: [Roboflow Universe – Accident Detection Model](https://universe.roboflow.com/object-detection/accident-detection-model) (CC BY 4.0).
- Object detection: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Segmentation: [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) (MIT); augmentation: [Albumentations](https://github.com/albumentations-team/albumentations) (MIT).
- Original project: Riva Parvez and Diva Gupta, i.mobilothon 4.0 (2024).
