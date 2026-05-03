"""
video_pipeline.py
=================
PPE detection pipeline using:
  - YOLOv8 (if weights available: ppe.pt / yolov8n.pt)
  - OpenCV HOG fallback for person detection
  - HSV colour segmentation for PPE items (gloves, vest, helmet)
  - Returns annotated frames + structured violation data
"""

import cv2
import numpy as np
import os
import tempfile
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class PPEResult:
    frame_idx:     int
    persons_count: int
    detected_ppe:  list[str]    = field(default_factory=list)
    missing_ppe:   list[str]    = field(default_factory=list)
    violations:    list[str]    = field(default_factory=list)   # "no_gloves", etc.
    risk_level:    str          = "Low"
    violation_count: int        = 0

    def to_dict(self) -> dict:
        return {
            "frame_idx":       self.frame_idx,
            "persons_count":   self.persons_count,
            "detected_ppe":    ", ".join(self.detected_ppe),
            "missing_ppe":     ", ".join(self.missing_ppe),
            "violations":      ", ".join(self.violations),
            "risk_level":      self.risk_level,
            "violation_count": self.violation_count,
        }


# ── PPE colour masks ───────────────────────────────────────────────────────────

def _build_masks(hsv: np.ndarray) -> dict:
    yellow = cv2.inRange(hsv, (18,  80,  80), (38, 255, 255))
    orange = cv2.inRange(hsv, ( 5, 100, 100), (18, 255, 255))
    blue   = cv2.inRange(hsv, (100,  55,  55), (135, 255, 255))
    green  = cv2.inRange(hsv, (40,   55,  55), ( 85, 255, 255))
    white  = cv2.inRange(hsv, (  0,   0, 185), (180,  40, 255))
    red1   = cv2.inRange(hsv, (  0, 100, 100), ( 10, 255, 255))
    red2   = cv2.inRange(hsv, (170, 100, 100), (180, 255, 255))
    skin   = cv2.inRange(hsv, (  0,  20,  60), ( 25, 165, 255))
    hivis  = cv2.inRange(hsv, (25,  80, 100), ( 55, 255, 255))

    gloves_any = cv2.bitwise_or(yellow,
                 cv2.bitwise_or(orange,
                 cv2.bitwise_or(blue,
                 cv2.bitwise_or(green,
                 cv2.bitwise_or(white,
                 cv2.bitwise_or(red1, red2))))))

    return {
        "gloves": gloves_any,
        "vest":   cv2.bitwise_or(orange, cv2.bitwise_or(yellow, hivis)),
        "helmet": white,
        "skin":   skin,
    }


def _region_pct(mask: np.ndarray, x1, y1, x2, y2) -> float:
    h, w = mask.shape
    x1,y1,x2,y2 = max(0,x1), max(0,y1), min(w,x2), min(h,y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float(mask[y1:y2, x1:x2].mean()) / 255.0


def _assess_person(masks: dict, px, py, pw, ph) -> tuple[list, list]:
    """Returns (detected_list, missing_list)."""
    bw, bh = pw, ph
    detected, missing = [], []

    # --- Safety Vest (mid torso) ---
    vest_pct = _region_pct(masks["vest"],
                            px+int(bw*.15), py+int(bh*.20),
                            px+int(bw*.85), py+int(bh*.65))
    if vest_pct > 0.04:
        detected.append("Safety Vest")
    else:
        missing.append("Safety Vest")

    # --- Hard Hat (top 22%) ---
    hat_pct = _region_pct(masks["helmet"],
                           px+int(bw*.20), py,
                           px+int(bw*.80), py+int(bh*.22))
    any_top = _region_pct(cv2.bitwise_or(masks["vest"], masks["helmet"]),
                           px+int(bw*.20), py,
                           px+int(bw*.80), py+int(bh*.22))
    if hat_pct > 0.06 or any_top > 0.12:
        detected.append("Hard Hat")
    else:
        missing.append("Hard Hat")

    # --- Gloves (lower arm / hand zones) ---
    gy1, gy2 = py+int(bh*.55), py+int(bh*.90)
    gl = _region_pct(masks["gloves"], px,             gy1, px+int(bw*.30), gy2)
    gr = _region_pct(masks["gloves"], px+int(bw*.70), gy1, px+pw,          gy2)
    sl = _region_pct(masks["skin"],   px,             gy1, px+int(bw*.30), gy2)
    sr = _region_pct(masks["skin"],   px+int(bw*.70), gy1, px+pw,          gy2)

    has_gloves  = gl > 0.06 or gr > 0.06
    bare_hands  = (sl > 0.06 or sr > 0.06) and not has_gloves

    if has_gloves:
        detected.append("Gloves")
    else:
        missing.append("Gloves")
        if bare_hands:
            detected.append("Bare Hands Detected")

    # --- Mask (face area: top 15%, central 40%) ---
    mx1 = px + int(bw*.30); mx2 = px + int(bw*.70)
    my1 = py + int(bh*.08); my2 = py + int(bh*.20)
    # mask typically mutes skin in face area
    face_skin = _region_pct(masks["skin"], mx1, my1, mx2, my2)
    face_non  = _region_pct(cv2.bitwise_not(masks["skin"]), mx1, my1, mx2, my2)
    if face_skin < 0.08:
        detected.append("Mask")
    else:
        missing.append("Mask")

    return detected, missing


# ── YOLO loader (optional) ─────────────────────────────────────────────────────

_yolo_model = None
_yolo_names: dict = {}

def _try_load_yolo() -> bool:
    global _yolo_model, _yolo_names
    if _yolo_model is not None:
        return True
    candidates = [
        "ppe.pt", "best.pt", "yolov8n.pt",
        os.path.join(os.path.dirname(__file__), "..", "models", "ppe.pt"),
        os.path.join(os.path.dirname(__file__), "..", "models", "yolov8n.pt"),
    ]
    for c in candidates:
        if os.path.exists(c):
            try:
                from ultralytics import YOLO
                _yolo_model = YOLO(c)
                _yolo_names = _yolo_model.names
                return True
            except Exception:
                continue
    return False


# ── Drawing helpers ────────────────────────────────────────────────────────────

RISK_COL  = {"High":   (0,  30, 220),
             "Medium": (0, 130, 255),
             "Low":    (0, 200,  70)}
PPE_COL   = {"Gloves":      (0, 210, 80),
             "Safety Vest": (0, 165, 255),
             "Hard Hat":    (50, 220, 255),
             "Mask":        (200, 80, 255),
             "Bare Hands Detected": (0, 40, 255)}


def _alpha_rect(frame, x1, y1, x2, y2, color, alpha=0.5):
    h, w = frame.shape[:2]
    x1,y1,x2,y2 = max(0,x1),max(0,y1),min(w-1,x2),min(h-1,y2)
    if x2<=x1 or y2<=y1: return
    sub = frame[y1:y2, x1:x2]
    rect = np.full_like(sub, color[::-1] if len(color)==3 else color)
    cv2.addWeighted(rect, alpha, sub, 1-alpha, 0, sub)
    frame[y1:y2, x1:x2] = sub


def _put_chip(frame, text, x, y, col, scale=0.42, thick=1):
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    _alpha_rect(frame, x, y-th-4, x+tw+10, y+bl+2, col, 0.75)
    cv2.putText(frame, text, (x+5, y),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (255,255,255), thick, cv2.LINE_AA)
    return tw + 14


def _draw_person_overlay(frame, px, py, pw, ph, detected, missing, risk, pid):
    col = RISK_COL[risk]
    cv2.rectangle(frame, (px, py), (px+pw, py+ph), col, 2)

    # Risk badge
    badge = f"{'⚠ ' if risk != 'Low' else '✓ '}{risk.upper()} RISK"
    (bw, bh), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.60, 2)
    by = max(bh+8, py-4)
    _alpha_rect(frame, px, by-bh-8, px+bw+14, by, col, 0.80)
    cv2.putText(frame, badge, (px+7, by-4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255,255,255), 2, cv2.LINE_AA)

    # Missing PPE tag
    if missing:
        miss = "Missing: " + ", ".join(missing)
        (mw, mh), _ = cv2.getTextSize(miss, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        my = by + mh + 8
        _alpha_rect(frame, px, by+2, px+mw+14, my+4, (20,20,20), 0.70)
        cv2.putText(frame, miss, (px+5, my),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (80,210,255), 1, cv2.LINE_AA)

    # Detected PPE chips at bottom
    cy = py + ph - 6
    for item in detected:
        ic = PPE_COL.get(item, (150,150,150))
        (tw, th), _ = cv2.getTextSize(item, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        if cy - th - 6 > py:
            _alpha_rect(frame, px+4, cy-th-4, px+tw+14, cy+2, ic, 0.75)
            cv2.putText(frame, item, (px+8, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255,255,255), 1, cv2.LINE_AA)
        cy -= th + 8

    # Highlight zones
    bw2, bh2 = pw, ph
    if "Gloves" in detected:
        cv2.rectangle(frame,(px,py+int(bh2*.55)),(px+int(bw2*.30),py+int(bh2*.90)),PPE_COL["Gloves"],1)
        cv2.rectangle(frame,(px+int(bw2*.70),py+int(bh2*.55)),(px+pw,py+int(bh2*.90)),PPE_COL["Gloves"],1)
    if "Safety Vest" in detected:
        cv2.rectangle(frame,(px+int(bw2*.15),py+int(bh2*.20)),(px+int(bw2*.85),py+int(bh2*.65)),PPE_COL["Safety Vest"],1)
    if "Hard Hat" in detected:
        cv2.rectangle(frame,(px+int(bw2*.20),py),(px+int(bw2*.80),py+int(bh2*.22)),PPE_COL["Hard Hat"],1)


def _draw_hud(frame, fidx, total, fps_v, n_high, n_med, n_low, n_persons):
    _alpha_rect(frame, 8, 8, 295, 230, (12,12,12), 0.72)
    cv2.rectangle(frame, (8,8), (295,230), (55,55,55), 1)
    lines = [
        ("BIOSEC MONITOR",             (255,210,40),  0.62, 2),
        (f"Frame {fidx}/{total}",       (170,170,170), 0.42, 1),
        (f"Speed {fps_v:.1f} fps",      (170,170,170), 0.42, 1),
        (f"Persons: {n_persons}",       (220,220,220), 0.44, 1),
        ("",                           (0,0,0),        0.20, 1),
        (f"HIGH   {n_high:>3} alerts",  RISK_COL["High"],   0.44, 1),
        (f"MEDIUM {n_med:>3} alerts",   RISK_COL["Medium"], 0.44, 1),
        (f"LOW    {n_low:>3} clean",    RISK_COL["Low"],    0.44, 1),
        ("",                           (0,0,0),         0.20, 1),
        ("Green  = Gloves",            PPE_COL["Gloves"],      0.38, 1),
        ("Orange = Vest",              PPE_COL["Safety Vest"], 0.38, 1),
        ("Cyan   = Hard Hat",          PPE_COL["Hard Hat"],    0.38, 1),
        ("Purple = Mask",              PPE_COL["Mask"],        0.38, 1),
    ]
    y = 34
    for text, col, scale, thick in lines:
        if text:
            cv2.putText(frame, text, (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)
        y += int(scale * 40 + 2)


# ── HOG person detector ────────────────────────────────────────────────────────

_hog = None
def _get_hog():
    global _hog
    if _hog is None:
        _hog = cv2.HOGDescriptor()
        _hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return _hog


def _detect_persons_hog(frame: np.ndarray) -> list[tuple]:
    """Returns list of (x,y,w,h) tuples."""
    hog = _get_hog()
    small = cv2.resize(frame, (640, 360))
    sx = frame.shape[1] / 640; sy = frame.shape[0] / 360
    rects, _ = hog.detectMultiScale(small, winStride=(8,8), padding=(4,4), scale=1.05)
    if len(rects) == 0:
        return []
    # Scale back & light NMS
    scaled = [(int(x*sx), int(y*sy), int(w*sx), int(h*sy)) for x,y,w,h in rects]
    return _nms(scaled)


def _nms(rects: list, overlap_thresh: float = 0.55) -> list:
    if len(rects) <= 1:
        return rects
    boxes = np.array([(x, y, x+w, y+h) for x,y,w,h in rects], dtype=float)
    areas = (boxes[:,2]-boxes[:,0]) * (boxes[:,3]-boxes[:,1])
    idxs  = np.argsort(areas)[::-1]
    keep  = []
    while len(idxs):
        i = idxs[0]; keep.append(i)
        xx1 = np.maximum(boxes[i,0], boxes[idxs[1:],0])
        yy1 = np.maximum(boxes[i,1], boxes[idxs[1:],1])
        xx2 = np.minimum(boxes[i,2], boxes[idxs[1:],2])
        yy2 = np.minimum(boxes[i,3], boxes[idxs[1:],3])
        inter = np.maximum(0, xx2-xx1) * np.maximum(0, yy2-yy1)
        iou   = inter / (areas[idxs[1:]] + areas[i] - inter)
        idxs  = idxs[np.where(iou <= overlap_thresh)[0] + 1]
    return [rects[k] for k in keep]


# ── Risk from PPE assessment ───────────────────────────────────────────────────

def _person_risk(missing: list) -> str:
    n = len(missing)
    if n >= 2: return "High"   # 2+ missing PPE = High
    if n >= 1: return "Medium"
    return "Low"


# ── Public API ─────────────────────────────────────────────────────────────────

def process_frame(frame: np.ndarray, frame_idx: int,
                  total_frames: int = 0, fps_val: float = 0.0,
                  risk_summary: dict = None) -> tuple[np.ndarray, PPEResult]:
    """
    Process a single frame. Returns (annotated_frame, PPEResult).
    """
    if risk_summary is None:
        risk_summary = {"High": 0, "Medium": 0, "Low": 0}

    H, W = frame.shape[:2]
    annotated = frame.copy()
    hsv   = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    masks = _build_masks(hsv)

    # ── Try YOLO first, fall back to HOG ──────────────────────────────────────
    persons = []
    if _try_load_yolo():
        try:
            results = _yolo_model(frame, conf=0.30, verbose=False)[0]
            all_detected, all_missing = [], []
            for box in results.boxes:
                x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
                cls  = int(box.cls[0])
                name = _yolo_names[cls].lower()
                if name == "person":
                    persons.append((x1, y1, x2-x1, y2-y1))
                elif any(k in name for k in ("glove","vest","helmet","mask","boot","goggle","hard")):
                    all_detected.append(_yolo_names[cls])
                elif name.startswith("no-") or name.startswith("no "):
                    all_missing.append(_yolo_names[cls].replace("no-","").replace("no ",""))
        except Exception:
            persons = _detect_persons_hog(frame)
    else:
        persons = _detect_persons_hog(frame)

    # ── Per-person PPE assessment ──────────────────────────────────────────────
    frame_detected, frame_missing, frame_violations = [], [], []
    frame_risk = {"High": 0, "Medium": 0, "Low": 0}

    for i, (px, py, pw, ph) in enumerate(persons):
        m = int(pw * 0.04)
        px = max(0, px-m); py = max(0, py-m)
        pw = min(W-px, pw+2*m); ph = min(H-py, ph+2*m)

        det, miss = _assess_person(masks, px, py, pw, ph)
        risk = _person_risk(miss)

        frame_detected.extend(det)
        frame_missing.extend(miss)
        frame_violations.extend([f"no_{m.lower().replace(' ','_')}" for m in miss])
        frame_risk[risk] += 1

        _draw_person_overlay(annotated, px, py, pw, ph, det, miss, risk, i)

    persons_count = len(persons)
    n_viol = len(set(frame_violations))
    overall_risk = ("High" if frame_risk["High"] > 0 else
                    "Medium" if frame_risk["Medium"] > 0 else "Low")

    # HUD
    rs = {k: risk_summary.get(k, 0) + frame_risk[k] for k in ("High","Medium","Low")}
    _draw_hud(annotated, frame_idx, total_frames, fps_val,
              rs["High"], rs["Medium"], rs["Low"], persons_count)

    # Timestamp
    ts = f"{frame_idx / max(total_frames, 1) * 100:.0f}%"
    cv2.putText(annotated, ts, (W-70, H-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150,150,150), 1, cv2.LINE_AA)

    result = PPEResult(
        frame_idx      = frame_idx,
        persons_count  = persons_count,
        detected_ppe   = list(set(frame_detected)),
        missing_ppe    = list(set(frame_missing)),
        violations     = list(set(frame_violations)),
        risk_level     = overall_risk,
        violation_count= n_viol,
    )
    return annotated, result


def process_video(
    input_path: str,
    output_path: str,
    progress_callback=None,
    max_frames: int = 0,
    skip: int = 1,
) -> list[PPEResult]:
    """
    Process a full video file. Returns list of PPEResult (one per processed frame).
    progress_callback(fraction: float, status: str) called periodically.
    """
    cap   = cv2.VideoCapture(input_path)
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FPS   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    TOTAL = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames > 0:
        TOTAL = min(TOTAL, max_frames)

    out = cv2.VideoWriter(output_path,
                          cv2.VideoWriter_fourcc(*"mp4v"),
                          FPS, (W, H))

    import time
    t0 = time.time()
    results: list[PPEResult] = []
    risk_summary = {"High": 0, "Medium": 0, "Low": 0}
    cached_frame: Optional[np.ndarray] = None
    cached_result: Optional[PPEResult] = None
    fidx = 0

    while fidx < TOTAL:
        ret, frame = cap.read()
        if not ret:
            break
        fidx += 1

        fps_val = fidx / max(time.time() - t0, 0.001)

        if fidx == 1 or fidx % (skip + 1) == 0:
            ann, res = process_frame(frame, fidx, TOTAL, fps_val, risk_summary)
            cached_frame  = ann
            cached_result = res
            for k in risk_summary:
                risk_summary[k] += res.risk_level == k
        else:
            # Re-use last annotated frame (faster)
            ann = cached_frame if cached_frame is not None else frame
            res = cached_result

        out.write(ann)

        if res is not None:
            results.append(res)

        if progress_callback and fidx % 10 == 0:
            progress_callback(fidx / TOTAL,
                              f"Frame {fidx}/{TOTAL} — {fps_val:.1f} fps")

        if max_frames > 0 and fidx >= max_frames:
            break

    cap.release()
    out.release()

    if progress_callback:
        progress_callback(1.0, "Done!")

    return results


def extract_thumbnail(video_path: str, frame_num: int = 0) -> Optional[np.ndarray]:
    """Extract a single frame from a video for preview."""
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None
