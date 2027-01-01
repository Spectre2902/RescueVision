"""RescueVision end-to-end pipeline.

Stage 1  Dashcam video  -> YOLO crash detector (best-F1 confidence + K-of-N frame filter)
Stage 2  In-cabin video -> (a) U-Net blood segmentation  (b) unconsciousness check
                           (MediaPipe face mesh + EAR / PERCLOS / head pose, adapted from
                           Ettore Candeloro's Driver-State-Detection, MIT)
Stage 3  Rule-based triage -> alert JSON + snapshot images (+ optional webhook POST)

The triage levels are transparent rules for a prototype, not a medical assessment.

Example:
    python pipeline/rescuevision.py --dashcam crash.mp4 --cabin cabin.mp4 \
        --crash-weights best.pt --blood-weights unet_resnet18_best_fp16.pt \
        --blood-metrics test_metrics.json --out alert_out
"""
import argparse
import collections
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import uuid

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FAINT_DIR = os.path.join(HERE, '..', 'faint_detection', 'driver_state_detection')


# ---------------------------------------------------------------- helpers
def k_of_n(hits, k, n):
    """For each position, True if at least k of the last n hits are True."""
    window, out = collections.deque(maxlen=n), []
    for h in hits:
        window.append(bool(h))
        out.append(sum(window) >= k)
    return out


def first_true(flags):
    return next((i for i, f in enumerate(flags) if f), None)


def to_web_video(src, dst, height=480):
    """Re-encode to browser-playable H.264 (needs ffmpeg); falls back to a plain copy."""
    ff = shutil.which('ffmpeg')
    if ff is None:
        shutil.move(src, dst)
        return False
    subprocess.run([ff, '-y', '-loglevel', 'error', '-i', src, '-vf', f'scale=-2:min({height}\\,ih)',
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '28', '-preset', 'veryfast',
                    '-movflags', '+faststart', '-an', dst], check=True)
    os.remove(src)
    return True


def longest_run(flags):
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


# ---------------------------------------------------------------- stage 1
class CrashDetector:
    def __init__(self, weights, conf=0.4, k=3, n=5, imgsz=640):
        from ultralytics import YOLO
        self.model, self.conf, self.k, self.n, self.imgsz = YOLO(weights), conf, k, n, imgsz

    def scan(self, video, annotated_path=None):
        cap = cv2.VideoCapture(video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        writer = None
        if annotated_path:
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter(annotated_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        hits, confs, boxes, frames = [], [], [], []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
            c = r.boxes.conf.cpu().numpy() if len(r.boxes) else np.zeros(0)
            b = r.boxes.xyxy.cpu().numpy().astype(int) if len(c) else np.zeros((0, 4), int)
            hits.append(len(c) > 0)
            confs.append(float(c.max()) if len(c) else 0.0)
            boxes.append(b)
            frames.append(frame if len(c) else None)   # keep only frames with detections
            if writer is not None:
                vis = frame.copy()
                for (x1, y1, x2, y2), cc in zip(b, c):
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (40, 40, 255), 3)
                    cv2.putText(vis, f'{cc:.2f}', (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 255), 2)
                writer.write(vis)
        cap.release()
        if writer is not None:
            writer.release()
        flags = k_of_n(hits, self.k, self.n)
        self.timeline = dict(fps=fps, duration_s=round(len(hits) / fps, 2), conf_threshold=self.conf,
                             k=self.k, n=self.n, conf=[round(c, 3) for c in confs],
                             flagged=[int(f) for f in flags])
        idx = first_true(flags)
        if idx is None:
            return dict(detected=False, frames_analysed=len(hits), fps=fps)
        # best evidence frame: highest confidence within the flagged stretch
        lo, hi = max(0, idx - self.n + 1), min(len(hits), idx + 2 * self.n)
        best = max(range(lo, hi), key=lambda i: confs[i])
        snap = frames[best].copy()
        for x1, y1, x2, y2 in boxes[best]:
            cv2.rectangle(snap, (x1, y1), (x2, y2), (0, 0, 255), 3)
        return dict(detected=True, time_s=round(idx / fps, 2), confidence=round(max(confs[lo:hi]), 3),
                    frames_analysed=len(hits), fps=fps, snapshot=snap)


# ---------------------------------------------------------------- stage 2a
class BloodSegmenter:
    def __init__(self, weights, threshold, encoder='resnet18', short=576):
        import torch
        import segmentation_models_pytorch as smp
        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = smp.Unet(encoder, encoder_weights=None, in_channels=3, classes=1)
        state = torch.load(weights, map_location='cpu')
        self.model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in state.items()})
        self.model.to(self.device).eval()
        self.threshold, self.short = threshold, short
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)

    def __call__(self, frame_bgr):
        """Returns (coverage, probability map, resized RGB frame)."""
        img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        s = self.short / min(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        H, W = (h + 31) // 32 * 32, (w + 31) // 32 * 32
        x = cv2.copyMakeBorder(img, 0, H - h, 0, W - w, cv2.BORDER_CONSTANT, value=0)
        x = ((x / 255.0 - self.mean) / self.std).transpose(2, 0, 1).astype(np.float32)
        with self.torch.no_grad():
            prob = self.torch.sigmoid(self.model(self.torch.from_numpy(x)[None].to(self.device)))
        prob = prob[0, 0, :h, :w].float().cpu().numpy()
        return float((prob > 0.5).mean()), prob, img


# ---------------------------------------------------------------- stage 2b
FACE_MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/'
                  'face_landmarker/float16/1/face_landmarker.task')


def face_landmarker_model():
    path = os.path.join(os.path.expanduser('~'), '.cache', 'rescuevision', 'face_landmarker.task')
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(FACE_MODEL_URL, path)
    return path


class ConsciousnessMonitor:
    def __init__(self, fps):
        import mediapipe as mp
        sys.path.insert(0, os.path.abspath(FAINT_DIR))
        from attention_scorer import AttentionScorer
        from eye_detector import EyeDetector
        from pose_estimation import HeadPoseEstimator
        from utils import get_landmarks
        self.AttentionScorer, self.get_landmarks, self.fps = AttentionScorer, get_landmarks, fps
        self.eye, self.pose, self.scorer = EyeDetector(show_processing=False), HeadPoseEstimator(show_axis=False), None
        self._close = lambda: None
        if hasattr(mp, 'solutions'):            # older MediaPipe: legacy Face Mesh API
            mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, min_detection_confidence=0.5,
                                                   min_tracking_confidence=0.5, refine_landmarks=True)
            self._detect = lambda rgb, t: mesh.process(rgb).multi_face_landmarks
        else:                                   # newer MediaPipe: Tasks API (same 478 landmarks)
            from types import SimpleNamespace
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision
            opts = vision.FaceLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=face_landmarker_model()),
                running_mode=vision.RunningMode.VIDEO, num_faces=2)
            landmarker, last_ms = vision.FaceLandmarker.create_from_options(opts), [-1]
            self._close = landmarker.close

            def detect(rgb, t):
                ms = max(int(t * 1000), last_ms[0] + 1)   # timestamps must strictly increase
                last_ms[0] = ms
                res = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), ms)
                return [SimpleNamespace(landmark=f) for f in res.face_landmarks] or None
            self._detect = detect

    def update(self, frame_bgr, t):
        if self.scorer is None:
            self.scorer = self.AttentionScorer(t_now=t)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray3 = np.repeat(gray[:, :, None], 3, axis=2)
        lms = self._detect(gray3, t)
        if not lms:
            return dict(face=False)
        size = frame_bgr.shape[1], frame_bgr.shape[0]
        landmarks = self.get_landmarks(lms)
        ear = self.eye.get_EAR(frame=gray3, landmarks=landmarks)
        _, perclos = self.scorer.get_PERCLOS(t, self.fps, ear)
        gaze = self.eye.get_Gaze_Score(frame=gray3, landmarks=landmarks, frame_size=size)
        _, roll, pitch, yaw = self.pose.get_pose(frame=frame_bgr.copy(), landmarks=landmarks, frame_size=size)
        asleep, _, slumped = self.scorer.eval_scores(t_now=t, ear_score=ear, gaze_score=gaze,
                                                     head_roll=roll, head_pitch=pitch, head_yaw=yaw)
        return dict(face=True, ear=None if ear is None else float(ear), perclos=float(perclos),
                    eyes_closed=bool(asleep), head_slumped=bool(slumped))


def analyse_cabin(video, start_s, window_s, blood=None, conscious_cls=None,
                  process_fps=10, blood_every=5, k=3, n=5, annotated_path=None):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000)
    writer, last_mask = None, None
    if annotated_path:
        fw, fh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(annotated_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (fw, fh))
    t_blood, t_state = [], []
    step = max(int(round(fps / process_fps)), 1)
    monitor, monitor_error = None, None
    if conscious_cls is not None:
        try:
            monitor = conscious_cls(process_fps)
        except Exception as e:                         # e.g. mediapipe not installed
            monitor_error = f'{type(e).__name__}: {e}'
    cov, blood_best, states, i = [], (0.0, None), [], 0
    while True:
        ok, frame = cap.read()
        t = start_s + i / fps
        if not ok or t > start_s + window_s:
            break
        if i % step == 0:
            j = i // step
            if blood is not None and j % blood_every == 0:
                c, prob, img = blood(frame)
                cov.append(c); t_blood.append(round(t - start_s, 2))
                last_mask = cv2.resize((prob > 0.5).astype(np.uint8), (frame.shape[1], frame.shape[0]),
                                       interpolation=cv2.INTER_NEAREST).astype(bool)
                if c > blood_best[0]:
                    vis = img.copy()
                    m = prob > 0.5
                    vis[m] = (0.45 * vis[m] + 0.55 * np.array([0, 255, 0])).astype(np.uint8)
                    blood_best = (c, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
            if monitor is not None:
                try:
                    states.append(monitor.update(frame, t))
                except Exception as e:
                    states.append(dict(face=False, error=str(e)))
                t_state.append(round(t - start_s, 2))
        if writer is not None:
            vis = frame.copy()
            if last_mask is not None and last_mask.any():
                vis[last_mask] = (0.45 * vis[last_mask] + 0.55 * np.array([60, 60, 255])).astype(np.uint8)
            writer.write(vis)
        i += 1
    cap.release()
    if writer is not None:
        writer.release()
    if monitor is not None:
        monitor._close()   # close MediaPipe cleanly (avoids noisy errors at exit)

    out = dict(seconds_analysed=round(min(i / fps, window_s), 1))
    timeline = dict(start_s=start_s)
    if blood is not None:
        smooth = np.convolve(cov, np.ones(3) / 3, mode='same') if len(cov) >= 3 else np.array(cov)
        flagged = k_of_n(smooth >= blood.threshold, min(k, len(cov)) or 1, n)
        timeline['blood'] = dict(t=t_blood, coverage_pct=[round(100 * c, 2) for c in cov],
                                 flagged=[int(f) for f in flagged], threshold_pct=round(100 * blood.threshold, 3))
        out['blood'] = dict(detected=bool(any(flagged)), max_coverage_pct=round(100 * max(cov, default=0), 2),
                            samples=len(cov), snapshot=blood_best[1])
    if conscious_cls is not None:
        if monitor is None:
            out['consciousness'] = dict(available=False, reason=monitor_error)
        else:
            per_s = process_fps
            out['consciousness'] = dict(
                available=True,
                unresponsive=bool(any(s.get('eyes_closed') or s.get('head_slumped') for s in states)),
                eyes_closed_longest_s=round(longest_run([s.get('eyes_closed', False) for s in states]) / per_s, 1),
                face_missing_longest_s=round(longest_run([not s.get('face') for s in states]) / per_s, 1),
                samples=len(states))
            timeline['consciousness'] = dict(
                t=t_state, face=[int(bool(s.get('face'))) for s in states],
                eyes_closed=[int(bool(s.get('eyes_closed'))) for s in states],
                head_slumped=[int(bool(s.get('head_slumped'))) for s in states])
    out['timeline'] = timeline
    return out


# ---------------------------------------------------------------- stage 3
def triage(crash, cabin):
    if not crash.get('detected'):
        return dict(level=0, label='No crash detected', indicators=[])
    ind = []
    if cabin is None:
        ind.append('no in-cabin feed')
    else:
        b, c = cabin.get('blood'), cabin.get('consciousness')
        if b and b['detected']:
            ind.append('visible blood')
        if c and c.get('available') and c['unresponsive']:
            ind.append('occupant possibly unresponsive')
        if c and c.get('available') and c['face_missing_longest_s'] >= 3:
            ind.append('occupant face not visible')
    injury = [x for x in ind if x in ('visible blood', 'occupant possibly unresponsive')]
    level = 1 + len(injury)
    if level == 1 and ('occupant face not visible' in ind or 'no in-cabin feed' in ind):
        level = 2
    labels = {1: 'Crash - no injury signs detected', 2: 'Crash - possible injury, check occupants',
              3: 'Crash - critical: blood and unresponsive occupant'}
    return dict(level=level, label=labels[level], indicators=ind)


def build_alert(crash, cabin, lat=None, lon=None):
    strip = lambda d: {k: v for k, v in d.items() if k != 'snapshot'} if d else d
    cab = None
    if cabin is not None:
        cab = {k: (strip(v) if isinstance(v, dict) else v) for k, v in cabin.items() if k != 'timeline'}
    return dict(
        event_id=uuid.uuid4().hex[:12],
        created_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        location=dict(lat=lat, lon=lon) if lat is not None and lon is not None else 'not provided',
        crash=strip(crash),
        occupant=cab,
        triage=triage(crash, cabin),
        disclaimer='Prototype output. Triage levels are simple rules, not a medical assessment.')


def main():
    ap = argparse.ArgumentParser(description='RescueVision end-to-end pipeline')
    ap.add_argument('--dashcam', required=True)
    ap.add_argument('--cabin', help='in-cabin video (optional)')
    ap.add_argument('--synced', action='store_true',
                    help='cabin video shares the dashcam timeline: start cabin analysis at the crash time')
    ap.add_argument('--window', type=float, default=15, help='seconds of cabin video to analyse')
    ap.add_argument('--crash-weights', required=True)
    ap.add_argument('--crash-conf', type=float, default=0.4)
    ap.add_argument('--blood-weights')
    ap.add_argument('--blood-metrics', help='test_metrics.json from the blood notebook (reads the best-F1 threshold)')
    ap.add_argument('--blood-threshold', type=float, default=0.001)
    ap.add_argument('--no-consciousness', action='store_true')
    ap.add_argument('--lat', type=float); ap.add_argument('--lon', type=float)
    ap.add_argument('--webhook', help='optional URL to POST the alert JSON to')
    ap.add_argument('--out', default='rescuevision_out')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print('[1/3] Scanning dashcam for a crash...')
    tmp = tempfile.mkdtemp()
    detector = CrashDetector(a.crash_weights, conf=a.crash_conf)
    crash = detector.scan(a.dashcam, annotated_path=os.path.join(tmp, 'front.mp4'))
    to_web_video(os.path.join(tmp, 'front.mp4'), os.path.join(a.out, 'front.mp4'))
    print('      ', 'crash at %.1fs (conf %.2f)' % (crash['time_s'], crash['confidence']) if crash['detected'] else 'no crash')

    cabin = None
    if crash['detected'] and a.cabin:
        thr = a.blood_threshold
        if a.blood_metrics and os.path.exists(a.blood_metrics):
            for r in json.load(open(a.blood_metrics)).get('test_image_level', []):
                if str(r.get('model', '')).startswith('U-Net, best-F1'):
                    thr = float(r['threshold'])
        blood = BloodSegmenter(a.blood_weights, thr) if a.blood_weights else None
        print(f'[2/3] Checking occupants (blood threshold {thr:.5f})...')
        cabin = analyse_cabin(a.cabin, crash['time_s'] if a.synced else 0.0, a.window, blood=blood,
                              conscious_cls=None if a.no_consciousness else ConsciousnessMonitor,
                              annotated_path=os.path.join(tmp, 'cabin.mp4'))
        to_web_video(os.path.join(tmp, 'cabin.mp4'), os.path.join(a.out, 'cabin.mp4'))

    print('[3/3] Building alert...')
    alert = build_alert(crash, cabin, a.lat, a.lon)
    snaps = []
    if crash.get('snapshot') is not None:
        cv2.imwrite(os.path.join(a.out, 'crash.jpg'), crash['snapshot']); snaps.append('crash.jpg')
    if cabin and cabin.get('blood') and cabin['blood'].get('snapshot') is not None:
        cv2.imwrite(os.path.join(a.out, 'blood.jpg'), cabin['blood']['snapshot']); snaps.append('blood.jpg')
    alert['snapshots'] = snaps
    with open(os.path.join(a.out, 'alert.json'), 'w') as f:
        json.dump(alert, f, indent=2)
    timeline = dict(
        clip=os.path.basename(a.dashcam), created_utc=alert['created_utc'],
        front=dict(video='front.mp4', **detector.timeline),
        crash_time_s=crash.get('time_s'),
        cabin=None if cabin is None else dict(video='cabin.mp4', synced=a.synced,
                                              # cabin t is relative to the crash time on the dashboard timeline
                                              offset_s=crash['time_s'],
                                              **cabin['timeline']),
        alert=alert)
    with open(os.path.join(a.out, 'timeline.json'), 'w') as f:
        json.dump(timeline, f)
    print(json.dumps(alert, indent=2))
    if a.webhook and alert['triage']['level'] > 0:
        req = urllib.request.Request(a.webhook, data=json.dumps(alert).encode(),
                                     headers={'Content-Type': 'application/json'})
        print('webhook status:', urllib.request.urlopen(req, timeout=10).status)


if __name__ == '__main__':
    main()
