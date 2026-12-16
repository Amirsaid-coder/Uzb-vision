#!/usr/bin/env python3
"""
Offline Video-to-Landmarks Dataset Importer for imo-ishora.uz (UzSL / O'zIIT).

Extracts 32x166 MediaPipe Holistic landmark sequences (2x21 hand keypoints + 12 upper-body pose
keypoints + 4 facial non-manual cues) from local UzSL reference videos (e.g., videos downloaded
from imo-ishora.uz or recorded in studio) and writes `uzsl_recorded_dataset.json` ready for
`ml_training/train_uzsl_tflite.py`.

Expected local directory layout:
  videos_dir/
    salom/
      sample_01.mp4
      sample_02.mp4
    rahmat/
      sample_01.mp4
    toshkent/
      ...

Folder names are matched automatically against `uzbek_text` or `id` in
`app/src/main/assets/uzsl_lexicon_1024.json`.

Usage (local workstation with opencv-python & mediapipe installed):
  python3 ml_training/import_imo_ishora_dataset.py \
      --videos-dir ./imo_ishora_videos \
      --lexicon app/src/main/assets/uzsl_lexicon_1024.json \
      --output ./uzsl_recorded_dataset.json
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

SEQ_LEN = 32
FEATURE_DIM = 166


def normalize_key(text: str) -> str:
    return "".join(ch for ch in text.lower().strip() if ch.isalnum())


def load_lexicon_lookup(lexicon_path: str):
    with open(lexicon_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    by_key = {}
    for entry in data.get("classes", []):
        by_key[normalize_key(entry["uzbek_text"])] = entry
        by_key[normalize_key(entry["id"])] = entry
        by_key[str(entry["class_id"])] = entry
    return by_key


def encode_hand_landmarks(landmarks, out_vec, offset: int):
    wrist = landmarks[0]
    mid_mcp = landmarks[9]
    palm_scale = max(math.hypot(mid_mcp.x - wrist.x, mid_mcp.y - wrist.y), 0.035)
    anchor_x = max(-1.5, min(1.5, (wrist.x - 0.5) * 1.4))
    anchor_y = max(-1.5, min(1.5, (wrist.y - 0.5) * 1.4))
    anchor_z = max(-1.0, min(1.0, wrist.z))
    for i in range(21):
        p = landmarks[i]
        out_vec[offset + i * 3 + 0] = round(max(-3.5, min(3.5, (p.x - wrist.x) / palm_scale)) + anchor_x, 4)
        out_vec[offset + i * 3 + 1] = round(max(-3.5, min(3.5, (p.y - wrist.y) / palm_scale)) + anchor_y, 4)
        out_vec[offset + i * 3 + 2] = round(max(-3.5, min(3.5, (p.z - wrist.z) / palm_scale)) + anchor_z, 4)


def resample_frames(frames, target_len: int = SEQ_LEN):
    if not frames:
        return [[0.0] * FEATURE_DIM for _ in range(target_len)]
    n = len(frames)
    if n == 1:
        return [list(frames[0]) for _ in range(target_len)]
    out = []
    for t in range(target_len):
        pos = t * (n - 1) / float(target_len - 1)
        i0 = int(pos)
        i1 = min(i0 + 1, n - 1)
        frac = pos - i0
        f0, f1 = frames[i0], frames[i1]
        out.append([round(f0[d] * (1.0 - frac) + f1[d] * frac, 4) for d in range(FEATURE_DIM)])
    return out


def extract_video_sequence(video_path: Path, mp_holistic):
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    raw_frames = []
    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = holistic.process(rgb)
            vec = [0.0] * FEATURE_DIM
            if res.right_hand_landmarks:
                encode_hand_landmarks(res.right_hand_landmarks.landmark, vec, 0)
            if res.left_hand_landmarks:
                encode_hand_landmarks(res.left_hand_landmarks.landmark, vec, 63)
            if res.pose_landmarks:
                pose = res.pose_landmarks.landmark
                upper_indices = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23]
                ls, rs = pose[11], pose[12]
                cx, cy = (ls.x + rs.x) * 0.5, (ls.y + rs.y) * 0.5
                span = max(math.hypot(rs.x - ls.x, rs.y - ls.y), 0.08)
                for idx, p_idx in enumerate(upper_indices):
                    p = pose[p_idx]
                    vec[126 + idx * 3 + 0] = round(max(-3.0, min(3.0, (p.x - cx) / span)), 4)
                    vec[126 + idx * 3 + 1] = round(max(-3.0, min(3.0, (p.y - cy) / span)), 4)
                    vec[126 + idx * 3 + 2] = round(max(-3.0, min(3.0, p.z / span)), 4)
            raw_frames.append(vec)
    cap.release()
    return resample_frames(raw_frames, SEQ_LEN) if raw_frames else None


def main():
    parser = argparse.ArgumentParser(description="Extract 32x166 UzSL landmarks from imo-ishora.uz videos")
    parser.add_argument("--videos-dir", required=True, help="Root folder containing per-gesture video subfolders")
    parser.add_argument("--lexicon", default="app/src/main/assets/uzsl_lexicon_1024.json")
    parser.add_argument("--output", default="uzsl_recorded_dataset.json")
    args = parser.parse_args()

    try:
        import mediapipe as mp
    except ImportError:
        print("Install mediapipe and opencv-python first: pip install mediapipe opencv-python", file=sys.stderr)
        sys.exit(1)

    lookup = load_lexicon_lookup(args.lexicon)
    root_dir = Path(args.videos_dir)
    samples = []
    exts = {".mp4", ".mov", ".webm", ".mkv", ".avi"}

    for subdir in sorted(p for p in root_dir.iterdir() if p.is_dir()):
        entry = lookup.get(normalize_key(subdir.name))
        if not entry:
            print(f"[SKIP] Unmatched folder: {subdir.name}")
            continue
        for vid in sorted(subdir.iterdir()):
            if vid.suffix.lower() not in exts:
                continue
            seq = extract_video_sequence(vid, mp.solutions.holistic)
            if seq is None:
                continue
            samples.append({
                "class_id": entry["class_id"],
                "uzbek_text": entry["uzbek_text"],
                "russian_hint": entry["russian_hint"],
                "category": entry["category"],
                "source": "imo-ishora.uz",
                "frames": seq,
            })
            print(f"[OK] #{entry['class_id']} {entry['uzbek_text']} <- {vid.name}")

    payload = {
        "schema_version": 2,
        "source": "imo-ishora.uz",
        "exported_at_ms": int(time.time() * 1000),
        "sample_count": len(samples),
        "samples": samples,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    print(f"Exported {len(samples)} UzSL video sequences to {args.output}")


if __name__ == "__main__":
    main()
