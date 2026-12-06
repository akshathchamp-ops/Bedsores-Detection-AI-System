import threading
import time

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from segment_local import ask_local, COLORS

REPO = "MrCzaro/Pressure_sore_classifier_YOLO"
FONT = cv2.FONT_HERSHEY_SIMPLEX
MIN_AREA = 2000  # ignore outlines smaller than this many pixels
binary = YOLO(hf_hub_download(REPO, "yolo/Binary_YOLOv11s.pt"))

lock = threading.Lock()
shared = {
    "frame": None,
    "presence": "YOLO: checking...",
    "status": "Starting...",
    "gemma_result": None,  # None = nothing new, False = no wound, (pts, stage, conf) = wound
}
running = True


def presence_worker():
    while running:
        with lock:
            frame = None if shared["frame"] is None else shared["frame"].copy()
        if frame is None:
            time.sleep(0.05)
            continue
        r = binary(frame, verbose=False)[0]
        label = r.names[int(r.probs.top1)]
        conf = float(r.probs.top1conf)
        with lock:
            shared["presence"] = f"YOLO: {label} {conf:.2f}"


def gemma_worker():
    while running:
        with lock:
            frame = None if shared["frame"] is None else shared["frame"].copy()
            shared["status"] = "Gemma analyzing..."
        if frame is None:
            time.sleep(0.1)
            continue
        cv2.imwrite("snap_gemma.jpg", frame)
        try:
            res = ask_local("snap_gemma.jpg")
        except (Exception, SystemExit) as e:
            with lock:
                shared["status"] = f"Gemma error: {str(e)[:60]}"
            time.sleep(2)
            continue

        h, w = frame.shape[:2]
        poly = res.get("polygon") or []
        result = False
        if res.get("present") and len(poly) >= 3:
            pts = np.array([[float(x) * w, float(y) * h] for x, y in poly], np.float32)
            if cv2.contourArea(pts) >= MIN_AREA:
                result = (pts, res.get("stage", "unknown"), float(res.get("confidence", 0)))

        with lock:
            shared["gemma_result"] = result
            shared["status"] = f"Gemma: {result[1]}" if result else "Gemma: no wound found"


def track(prev_gray, gray, poly):
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(mask, [poly.astype(np.int32)], 255)
    p0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=100, qualityLevel=0.01, minDistance=5, mask=mask)
    if p0 is None or len(p0) < 6:
        return poly
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, winSize=(21, 21), maxLevel=3)
    ok = st.flatten() == 1
    good0, good1 = p0[ok], p1[ok]
    if len(good0) < 6:
        return poly
    M, _ = cv2.estimateAffinePartial2D(good0, good1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None:
        return poly
    return cv2.transform(poly.reshape(-1, 1, 2), M.astype(np.float32)).reshape(-1, 2).astype(np.float32)


def _grabcut(frame, poly):
    h, w = frame.shape[:2]
    x, y, bw, bh = cv2.boundingRect(poly.astype(np.int32))
    pad = int(max(bw, bh) * 0.3) + 5
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
    roi = frame[y0:y1, x0:x1]
    if roi.shape[0] < 20 or roi.shape[1] < 20:
        return poly

    scale = min(1.0, 300 / max(roi.shape[:2]))
    small = cv2.resize(roi, None, fx=scale, fy=scale)
    local = ((poly - np.array([x0, y0], np.float32)) * scale).astype(np.int32)

    inside = np.zeros(small.shape[:2], np.uint8)
    cv2.fillPoly(inside, [local], 255)
    outer = cv2.dilate(inside, np.ones((25, 25), np.uint8))
    eroded = cv2.erode(inside, np.ones((9, 9), np.uint8))

    gc_mask = np.full(small.shape[:2], cv2.GC_BGD, np.uint8)
    gc_mask[outer > 0] = cv2.GC_PR_BGD
    gc_mask[inside > 0] = cv2.GC_PR_FGD
    gc_mask[eroded > 0] = cv2.GC_FGD

    # GrabCut needs both wound and background pixels, or it crashes
    has_fg = np.count_nonzero((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)) > 0
    has_bg = np.count_nonzero((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD)) > 0
    if not (has_fg and has_bg):
        return poly

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(small, gc_mask, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)

    fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return poly
    c = max(cnts, key=cv2.contourArea)
    # Reject refinements that changed the size a lot (likely a bad grab)
    ratio = cv2.contourArea(c) / max(1.0, cv2.contourArea(local.reshape(-1, 1, 2)))
    if not (0.5 < ratio < 2.0):
        return poly
    approx = cv2.approxPolyDP(c, 0.004 * cv2.arcLength(c, True), True).reshape(-1, 2)
    if len(approx) < 3:
        return poly
    return (approx / scale + np.array([x0, y0])).astype(np.float32)


def refine(frame, poly):
    try:
        return _grabcut(frame, poly)
    except cv2.error:
        return poly


def draw_outline(img, poly, stage, conf):
    pts = poly.astype(np.int32)
    color = COLORS.get(stage, (255, 255, 255))
    overlay = img.copy()
    cv2.fillPoly(overlay, [pts], color)
    img[:] = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)
    cv2.polylines(img, [pts], True, color, 3)

    label = f"{stage} {conf:.2f}"
    x, y = int(pts[:, 0].min()), int(pts[:, 1].min())
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.7, 2)
    cv2.rectangle(img, (x, max(0, y - th - 14)), (x + tw + 12, y), color, -1)
    cv2.putText(img, label, (x + 6, max(th, y - 7)), FONT, 0.7, (255, 255, 255), 2)


def main():
    global running
    threading.Thread(target=presence_worker, daemon=True).start()
    threading.Thread(target=gemma_worker, daemon=True).start()

    cap = cv2.VideoCapture(0)  # try 1 if the wrong camera opens
    if not cap.isOpened():
        raise SystemExit("Could not open camera. Check System Settings > Privacy & Security > Camera.")

    poly, stage, conf = None, None, 0.0
    prev_gray = None
    n = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        with lock:
            shared["frame"] = frame
            pending = shared["gemma_result"]
            shared["gemma_result"] = None
            presence, status = shared["presence"], shared["status"]

        try:
            if pending is False:
                poly, stage = None, None
            elif pending is not None:
                new_poly, stage, conf = pending
                poly = refine(frame, new_poly)
            elif poly is not None and prev_gray is not None:
                poly = track(prev_gray, gray, poly)
                if poly is not None and n % 15 == 0:
                    poly = refine(frame, poly)
        except Exception as e:
            poly, stage = None, None
            with lock:
                shared["status"] = f"Recovered from error: {str(e)[:50]}"
        prev_gray = gray

        view = frame.copy()
        if poly is not None and len(poly) >= 3:
            draw_outline(view, poly, stage, conf)
        else:
            status = status if poly is None and "Gemma" in status else "Waiting for Gemma..."
        cv2.putText(view, presence, (10, 30), FONT, 0.8, (0, 255, 0), 2)
        cv2.putText(view, status, (10, 60), FONT, 0.6, (255, 255, 255), 2)
        cv2.imshow("Derma live outline", view)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    running = False
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
