"""
Real-Time Face Analysis System  -  Python / OpenCV DNN
=======================================================
Detects faces and classifies Age & Gender from webcam or video.
Emotion detection is optional (skipped if model not found).

Usage:
    python face_analysis.py --camera 0
    python face_analysis.py --video path/to/video.mp4
    python face_analysis.py --camera 0 --save output.mp4
"""

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np


# ---- Labels -----------------------------------------------------------------
AGE_BUCKETS    = ["(0-2)", "(4-6)", "(8-12)", "(15-20)",
                  "(25-32)", "(38-43)", "(48-53)", "(60-100)"]
GENDER_LIST    = ["Male", "Female"]
EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

EMOTION_COLORS = {
    "Happy":    (0,   255, 255),
    "Sad":      (255, 100,   0),
    "Angry":    (0,     0, 255),
    "Surprise": (0,   255,   0),
    "Fear":     (200,   0, 200),
    "Disgust":  (0,   128,   0),
    "Neutral":  (200, 200, 200),
    "N/A":      (180, 180, 180),
}

AG_MEAN = (78.4263377603, 87.7689143744, 114.895847746)


# ---- Helpers ----------------------------------------------------------------
def load_net(proto, weights, label):
    if not Path(proto).exists() or not Path(weights).exists():
        return None
    net = cv2.dnn.readNetFromCaffe(proto, weights)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    print(f"  OK  {label}")
    return net


# ---- FaceDetector -----------------------------------------------------------
class FaceDetector:
    def __init__(self, models_dir, threshold=0.7):
        d = Path(models_dir)
        self.net = cv2.dnn.readNetFromCaffe(
            str(d / "deploy.prototxt"),
            str(d / "res10_300x300_ssd_iter_140000.caffemodel")
        )
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.threshold = threshold
        print("  OK  Face Detector")

    def detect(self, frame):
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)), 1.0, (300, 300),
            (104.0, 177.0, 123.0), swapRB=False
        )
        self.net.setInput(blob)
        dets = self.net.forward()
        faces = []
        for i in range(dets.shape[2]):
            conf = float(dets[0, 0, i, 2])
            if conf < self.threshold:
                continue
            x1 = max(0, int(dets[0, 0, i, 3] * w))
            y1 = max(0, int(dets[0, 0, i, 4] * h))
            x2 = min(w - 1, int(dets[0, 0, i, 5] * w))
            y2 = min(h - 1, int(dets[0, 0, i, 6] * h))
            if x2 > x1 and y2 > y1:
                faces.append({"bbox": (x1, y1, x2, y2), "confidence": conf})
        return faces


# ---- AgeGenderClassifier ----------------------------------------------------
class AgeGenderClassifier:
    def __init__(self, models_dir):
        d = Path(models_dir)
        self.age_net    = load_net(str(d/"age_deploy.prototxt"),    str(d/"age_net.caffemodel"),    "Age Model")
        self.gender_net = load_net(str(d/"gender_deploy.prototxt"), str(d/"gender_net.caffemodel"), "Gender Model")
        self.available  = (self.age_net is not None and self.gender_net is not None)
        if not self.available:
            print("  SKIP Age/Gender models not found - will show N/A")

    def classify(self, frame, face, pad=20):
        if not self.available:
            face.update({"gender": "N/A", "gender_confidence": 0,
                         "age_low": 0, "age_high": 0})
            return
        x1, y1, x2, y2 = face["bbox"]
        h, w = frame.shape[:2]
        px1 = max(0, x1 - pad); py1 = max(0, y1 - pad)
        px2 = min(w, x2 + pad); py2 = min(h, y2 + pad)
        crop = frame[py1:py2, px1:px2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(crop, (227, 227)), 1.0, (227, 227), AG_MEAN, swapRB=False
        )
        self.gender_net.setInput(blob)
        gp = self.gender_net.forward()[0]
        face["gender"] = GENDER_LIST[gp.argmax()]
        face["gender_confidence"] = float(gp.max())

        self.age_net.setInput(blob)
        ap = self.age_net.forward()[0]
        bucket = AGE_BUCKETS[ap.argmax()]
        lo, hi = map(int, bucket.strip("()").split("-"))
        face["age_low"] = lo; face["age_high"] = hi


# ---- EmotionClassifier ------------------------------------------------------
class EmotionClassifier:
    def __init__(self, models_dir):
        d = Path(models_dir)
        self.net = load_net(
            str(d/"emotion_deploy.prototxt"), str(d/"emotion_net.caffemodel"), "Emotion Model"
        )
        self.available = self.net is not None
        if not self.available:
            print("  SKIP Emotion model not found - will show N/A")

    def classify(self, gray_frame, face):
        if not self.available:
            face.update({"emotion": "N/A", "emotion_confidence": 0})
            return
        x1, y1, x2, y2 = face["bbox"]
        crop = gray_frame[y1:y2, x1:x2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(crop, (64, 64)), 1.0/255.0, (64, 64), (0,), swapRB=False
        )
        self.net.setInput(blob)
        prob = self.net.forward()[0]
        idx  = int(prob.argmax())
        face["emotion"] = EMOTION_LABELS[idx]
        face["emotion_confidence"] = float(prob[idx])


# ---- FaceAnalyzer -----------------------------------------------------------
class FaceAnalyzer:
    def __init__(self, models_dir, threshold=0.7):
        print("\nLoading models from:", models_dir)
        self.detector   = FaceDetector(models_dir, threshold)
        self.age_gender = AgeGenderClassifier(models_dir)
        self.emotion    = EmotionClassifier(models_dir)
        self._fps_buf   = deque(maxlen=30)
        self._t_last    = time.perf_counter()
        print("\nReady! Starting camera...\n")

    def analyze(self, frame):
        faces = self.detector.detect(frame)
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for face in faces:
            self.age_gender.classify(frame, face)
            self.emotion.classify(gray, face)
        self._update_fps()
        return faces

    def process_frame(self, frame):
        out   = frame.copy()
        faces = self.analyze(frame)
        self.draw_overlay(out, faces)
        return out

    def draw_overlay(self, frame, faces):
        for face in faces:
            x1, y1, x2, y2 = face["bbox"]
            color = EMOTION_COLORS.get(face.get("emotion", "N/A"), (200, 200, 200))

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Corner accents
            cl = 15
            for (px, py, dx, dy) in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
                cv2.line(frame, (px,py), (px+dx*cl, py),    color, 3)
                cv2.line(frame, (px,py), (px, py+dy*cl),    color, 3)

            # Label
            g   = face.get("gender","N/A")
            al  = face.get("age_low",0)
            ah  = face.get("age_high",0)
            em  = face.get("emotion","N/A")
            age_str = f"{al}-{ah}" if al or ah else "N/A"
            label = f"{g} | Age:{age_str} | {em}"

            (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            lx, ly = x1, y1 - 8
            cv2.rectangle(frame, (lx, ly+bl), (lx+tw, ly-th-4), color, cv2.FILLED)
            cv2.putText(frame, label, (lx, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 1, cv2.LINE_AA)

        # HUD
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Faces: {len(faces)}", (10,60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,255), 2, cv2.LINE_AA)

    @property
    def fps(self):
        return float(np.mean(self._fps_buf)) if self._fps_buf else 0.0

    def _update_fps(self):
        now = time.perf_counter()
        dt  = now - self._t_last
        if dt > 0:
            self._fps_buf.append(1.0 / dt)
        self._t_last = now


# ---- CLI --------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Real-Time Face Analysis")
    p.add_argument("--camera",     type=int,   default=0)
    p.add_argument("--video",      type=str,   default="")
    p.add_argument("--models",     type=str,   default="models")
    p.add_argument("--thresh",     type=float, default=0.7)
    p.add_argument("--save",       type=str,   default="")
    p.add_argument("--no-display", action="store_true")
    args = p.parse_args()

    # Check models folder exists
    if not Path(args.models).exists():
        print(f"\nERROR: Models folder '{args.models}' not found!")
        print("Run download_models.bat first to download model files.\n")
        sys.exit(1)

    # Check core model files exist
    required = ["deploy.prototxt", "res10_300x300_ssd_iter_140000.caffemodel"]
    for f in required:
        if not (Path(args.models) / f).exists():
            print(f"\nERROR: Required model file missing: {f}")
            print("Run download_models.bat first!\n")
            sys.exit(1)

    # Open video source
    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        print("\nERROR: Cannot open camera/video!")
        print("Tips:")
        print("  - Try --camera 1 instead of 0")
        print("  - Or use --video path\\to\\video.mp4\n")
        sys.exit(1)

    fw  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"Source: {fw}x{fh} @ {fps:.0f} FPS")

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, fps, (fw, fh))
        print(f"Saving to: {args.save}")

    analyser = FaceAnalyzer(args.models, args.thresh)
    print("Press Q in the window to quit.\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            result = analyser.process_frame(frame)
            if writer:
                writer.write(result)
            if not args.no_display:
                cv2.imshow("Face Analysis  (press Q to quit)", result)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        print("Done. Exited cleanly.")

if __name__ == "__main__":
    main()
