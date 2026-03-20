import cv2
import numpy as np
import argparse
import time
import os
import json
import csv

# Mapping for user-friendly colormap names
COLORMAPS = {
    "JET": cv2.COLORMAP_JET,
    "HOT": cv2.COLORMAP_HOT,
    "SUMMER": cv2.COLORMAP_SUMMER,
    "BONE": cv2.COLORMAP_BONE,
    "WINTER": cv2.COLORMAP_WINTER,
    "RAINBOW": cv2.COLORMAP_RAINBOW,
    "OCEAN": cv2.COLORMAP_OCEAN
}

def create_heatmap(input_video, output_video, decay=0.95, sensitivity=25, blur_size=15, colormap_name="JET", no_decay=False, zones=None, blur_faces=True):
    """
    Generates a motion heatmap from a video file with multi-zone logging, Privacy Blurring, and Dwell-time.
    """
    if input_video == '0':
        cap = cv2.VideoCapture(0)
    else:
        cap = cv2.VideoCapture(input_video)
        
    if not cap.isOpened():
        print(f"Error: Could not open video source {input_video}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.get(cv2.CAP_PROP_FPS) > 0 else 30
    
    if no_decay:
        decay = 1.0
        print("Mode: [TOTAL ACCUMULATION] - Permanent motion tracking.")
    else:
        print(f"Mode: [DECAYING HEATMAP] - Decay: {decay}")

    colormap_id = COLORMAPS.get(colormap_name.upper(), cv2.COLORMAP_JET)
    
    if zones is None:
        zones = [
            ("Entrance", 20, 50, 200, 300),
            ("Exit", width - 220, 50, 200, 300),
            ("Aisle", width // 2 - 100, height // 2 - 150, 200, 300)
        ]
    
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
    accumulator = np.zeros((height, width), dtype=np.float32)
    dwell_matrix = np.zeros((height, width), dtype=np.float32)
    
    # GDPR Privacy: Load Cascade
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    
    logs = []
    basename = output_video.replace('.mp4', '')
    
    print(f"Processing: {input_video}...")
    frame_count = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_count += 1
        
        # A. Privacy Blurring (GDPR)
        if blur_faces and frame_count % 5 == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            for (x, y, w, h) in faces:
                roi = frame[y:y+h, x:x+w]
                roi = cv2.GaussianBlur(roi, (51, 51), 30)
                frame[y:y+h, x:x+w] = roi

        # B. Motion Analytics
        fg_mask = bg_subtractor.apply(frame)
        _, motion_mask = cv2.threshold(fg_mask, sensitivity, 255, cv2.THRESH_BINARY)
        
        if decay < 1.0: accumulator *= decay
        mask_float = motion_mask.astype(np.float32) / 255.0
        accumulator += mask_float
        dwell_matrix += mask_float # Cumulative occupancy

        # C. Visualization
        max_val = np.max(accumulator)
        norm_acc = (accumulator / (max_val if max_val > 0 else 1) * 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(cv2.GaussianBlur(norm_acc, (blur_size, blur_size), 0), colormap_id)
        
        overlay = cv2.addWeighted(frame, 0.4, heatmap_color, 0.6, 0)
        
        # D. Zone Processing
        frame_log = {"frame": frame_count, "timestamp": round(frame_count / fps, 2)}
        for i, (name, zx, zy, zw, zh) in enumerate(zones):
            cv2.rectangle(overlay, (zx, zy), (zx + zw, zy + zh), (0, 255, 0), 2)
            count = cv2.countNonZero(motion_mask[zy:zy+zh, zx:zx+zw])
            frame_log[name] = count
            cv2.putText(overlay, f"{name}: {count}", (20, 60 + (i * 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        logs.append(frame_log)
        cv2.putText(overlay, f"Analytics Active | FPS: {fps:.1f}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        out.write(overlay)

    cap.release()
    out.release()
    
    # Export Data
    with open(f"{basename}_data.json", 'w') as f: json.dump(logs, f, indent=2)
    with open(f"{basename}_data.csv", 'w', newline='') as f:
        if logs:
            dw = csv.DictWriter(f, fieldnames=logs[0].keys())
            dw.writeheader()
            dw.writerows(logs)
            
    # Export Snapshots
    if max_val > 0:
        cv2.imwrite(f"{basename}_mask.png", np.clip(accumulator * (255/max_val), 0, 255).astype(np.uint8))
        cv2.imwrite(f"{basename}_snapshot.png", cv2.applyColorMap((accumulator/max_val*255).astype(np.uint8), colormap_id))
        # Dwell time snapshot
        dwell_max = np.max(dwell_matrix)
        if dwell_max > 0:
            dwell_snap = cv2.applyColorMap((dwell_matrix/dwell_max*255).astype(np.uint8), cv2.COLORMAP_HOT)
            cv2.imwrite(f"{basename}_dwell.png", dwell_snap)

    print(f"Logic Complete in {time.time() - start_time:.2f}s.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="0")
    parser.add_argument("--output", default="result.mp4")
    parser.add_argument("--no-decay", action="store_true")
    parser.add_argument("--colormap", default="JET")
    args = parser.parse_args()
    create_heatmap(args.input, args.output, no_decay=args.no_decay, colormap_name=args.colormap)
