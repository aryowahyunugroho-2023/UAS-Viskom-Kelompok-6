import cv2
import os
import matplotlib.pyplot as plt
from ultralytics import YOLO
import mediapipe as mp
import numpy as np
from collections import deque
import time

# --- KONFIGURASI ---
MODEL_PATH = "yolov8n.pt"
CONF_THRESHOLD = 0.3
SAVE_DIR = "suspicious_evidence"
os.makedirs(SAVE_DIR, exist_ok=True)

# Threshold untuk deteksi mencurigakan
GAZE_AWAY_THRESHOLD = 0.19
GAZE_VERTICAL_THRESHOLD = 0.19
HEAD_YAW_THRESHOLD = 20
HEAD_PITCH_THRESHOLD = 5
SUSPICIOUS_DURATION = 2
EYE_AR_THRESHOLD = 0.21
BLINK_CONSECUTIVE_FRAMES = 3
GAZE_CONSISTENCY_THRESHOLD = 0.18

# === HEATMAP CLASS ===
class HeatmapAccumulator:
    def __init__(self, width=320, height=240):
        self.w = width
        self.h = height
        self.heatmap_data = np.zeros((self.h, self.w), dtype=np.float32)
        self.zone_counts = {
            "Top-Left": 0, "Top-Center": 0, "Top-Right": 0,
            "Mid-Left": 0, "Center": 0, "Mid-Right": 0,
            "Bottom-Left": 0, "Bottom-Center": 0, "Bottom-Right": 0
        }

    def update(self, norm_x, norm_y):
        nx = max(0.0, min(1.0, norm_x))
        ny = max(0.0, min(1.0, norm_y))
        
        ix = int(nx * (self.w - 1))
        iy = int(ny * (self.h - 1))
        
        r = 7
        try:
            self.heatmap_data[iy-r:iy+r+1, ix-r:ix+r+1] += 1.0
        except:
            pass

        # Update Zone Counter
        x_threshold = 0.5
        y_threshold = 0.5
        x_tol_left = 0.08
        x_tol_right = 0.08
        y_tol_up = 0.06
        y_tol_down = 0.06

        col = "Left" if nx <= x_threshold - x_tol_left else ("Right" if nx > x_threshold + x_tol_right else "Center")
        row = "Top" if ny < y_threshold - y_tol_up else ("Bottom" if ny >= y_threshold + y_tol_down else "Mid")
        
        zone_name = f"{row}-{col}" if row != "Mid" or col != "Center" else "Center"
        self.zone_counts[zone_name] += 1

    def get_visual(self):
        if np.max(self.heatmap_data) == 0:
            return np.full((self.h, self.w, 3), 255, dtype=np.uint8)
            
        norm_map = cv2.normalize(self.heatmap_data, None, 0, 255, cv2.NORM_MINMAX)
        norm_map = np.uint8(norm_map)
        norm_map = cv2.GaussianBlur(norm_map, (15, 15), 0)
        color_map = cv2.applyColorMap(norm_map, cv2.COLORMAP_JET)
        
        mask_background = norm_map < 1
        color_map[mask_background] = [255, 255, 255]

        mask_circle = np.zeros((self.h, self.w), dtype=np.uint8)
        center = (self.w // 2, self.h // 2)
        radius = min(self.w, self.h) // 2
        cv2.circle(mask_circle, center, radius, 255, -1)
        
        heatmap_inside = cv2.bitwise_and(color_map, color_map, mask=mask_circle)
        white_bg = np.full_like(color_map, 255)
        background_outside = cv2.bitwise_and(white_bg, white_bg, mask=cv2.bitwise_not(mask_circle))
        final_map = cv2.add(heatmap_inside, background_outside)
        cv2.circle(final_map, center, radius, (200, 200, 200), 2)
        
        return final_map

    def get_dominant_zone(self):
        if not self.zone_counts:
            return "N/A"
        return max(self.zone_counts, key=self.zone_counts.get)

    def get_report(self):
        total = sum(self.zone_counts.values())
        if total == 0:
            return {}
            
        stats = {}
        for zone, count in self.zone_counts.items():
            pct = (count / total) * 100
            stats[zone] = round(pct, 1)
        return stats
    
    def classify_report(self):
        """Klasifikasi kontak mata berdasarkan persentase center"""
        total = sum(self.zone_counts.values())
        if total == 0:
            return "No Data"

        center_count = self.zone_counts.get("Center", 0)
        center_ratio = center_count / total

        if center_ratio >= 0.85:
            return "Excellent Eye Contact"
        elif center_ratio >= 0.7:
            return "Good Eye Contact"
        elif center_ratio >= 0.5:
            return "Inconsistent Eye Contact"
        else:
            return "Poor Eye Contact"


# === FUNGSI UTILITAS ===
def calculate_eye_aspect_ratio(eye_landmarks, frame_width, frame_height):
    top1 = eye_landmarks[0]
    bottom1 = eye_landmarks[1]
    top2 = eye_landmarks[2]
    bottom2 = eye_landmarks[3]
    left = eye_landmarks[4]
    right = eye_landmarks[5]
    
    v1 = abs((top1.y * frame_height) - (bottom1.y * frame_height))
    v2 = abs((top2.y * frame_height) - (bottom2.y * frame_height))
    h = abs((right.x * frame_width) - (left.x * frame_width))
    
    if h == 0:
        return 0.3
    
    ear = (v1 + v2) / (2.0 * h)
    return ear


def calculate_gaze_ratio(eye_landmarks, frame_width, frame_height):
    left_point = eye_landmarks[0]
    right_point = eye_landmarks[1]
    top_point = eye_landmarks[2]
    bottom_point = eye_landmarks[3]
    iris_center = eye_landmarks[4]
    
    left_x = int(left_point.x * frame_width)
    right_x = int(right_point.x * frame_width)
    iris_x = int(iris_center.x * frame_width)
    
    eye_width = right_x - left_x
    if eye_width == 0:
        horizontal_ratio = 0.5
    else:
        horizontal_ratio = (iris_x - left_x) / eye_width
    
    top_y = int(top_point.y * frame_height)
    bottom_y = int(bottom_point.y * frame_height)
    iris_y = int(iris_center.y * frame_height)
    
    eye_height = bottom_y - top_y
    if eye_height == 0:
        vertical_ratio = 0.5
    else:
        vertical_ratio = (iris_y - top_y) / eye_height
    
    return horizontal_ratio, vertical_ratio


def calculate_head_pose(face_landmarks, frame_width, frame_height):
    left_temple = face_landmarks[234]
    right_temple = face_landmarks[454]
    nose_tip = face_landmarks[1]
    chin = face_landmarks[152]
    forehead = face_landmarks[10]
    left_eye = face_landmarks[33]
    right_eye = face_landmarks[263]
    
    left_x = left_temple.x * frame_width
    right_x = right_temple.x * frame_width
    nose_x = nose_tip.x * frame_width
    
    forehead_y = forehead.y * frame_height
    chin_y = chin.y * frame_height
    nose_y = nose_tip.y * frame_height
    
    face_width = right_x - left_x
    if face_width == 0:
        face_width = 1
    
    face_center_x = (left_x + right_x) / 2
    nose_offset = nose_x - face_center_x
    normalized_offset = nose_offset / (face_width / 2)
    yaw = normalized_offset * 45
    
    face_height = chin_y - forehead_y
    if face_height == 0:
        face_height = 1
    
    expected_nose_y = forehead_y + (face_height * 0.6)
    nose_vertical_offset = nose_y - expected_nose_y
    normalized_vertical = nose_vertical_offset / (face_height / 2)
    pitch = normalized_vertical * 30
    
    left_eye_y = left_eye.y * frame_height
    right_eye_y = right_eye.y * frame_height
    eye_height_diff = right_eye_y - left_eye_y
    eye_distance = right_x - (left_eye.x * frame_width)
    
    if eye_distance != 0:
        roll = np.degrees(np.arctan(eye_height_diff / eye_distance))
    else:
        roll = 0
    
    return pitch, yaw, roll


# === MAIN PROGRAM ===
print(f"Memuat model {MODEL_PATH}...")
model = YOLO(MODEL_PATH)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Kamera tidak terdeteksi!")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0 or fps is None:
    fps = 30

# Variabel Tracking
history_person = []
history_phone = []
history_gaze = []
history_head_pose = []
suspicious_frames_data = [] 
max_people_detected = 0
total_phone_frames = 0
gaze_away_frames = 0
head_turned_frames = 0
frame_count = 0
cooldown_timer = 0

gaze_away_buffer = deque(maxlen=int(fps * SUSPICIOUS_DURATION))
head_turned_buffer = deque(maxlen=int(fps * SUSPICIOUS_DURATION))
blink_consecutive_counter = 0

gaze_calibration_frames = []
gaze_calibrated = False
CALIBRATION_FRAME_COUNT = 60

# Heatmap Trackers
gaze_heatmap = HeatmapAccumulator(400, 400)
head_heatmap = HeatmapAccumulator(400, 400)

print("Deteksi berjalan... Tekan 'q' untuk berhenti.")
print("Kalibrasi gaze tracking: Mohon lihat LANGSUNG ke kamera selama 2 detik pertama...")
print("Monitoring: Person Count | Phone | Gaze Direction | Head Pose")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Gagal membaca frame dari kamera.")
            break

        frame_count += 1
        h, w = frame.shape[:2]

        # YOLO DETECTION
        results = model.predict(frame, conf=CONF_THRESHOLD, classes=[0, 67], verbose=False)
        r = results[0]
        
        detected_classes = r.boxes.cls.tolist()
        boxes = r.boxes.xyxy.cpu().numpy()
        confidences = r.boxes.conf.cpu().numpy()
        
        valid_persons = []
        for i, cls in enumerate(detected_classes):
            if cls == 0.0:
                x1, y1, x2, y2 = boxes[i]
                conf = confidences[i]
                
                box_width = x2 - x1
                box_height = y2 - y1
                box_area = box_width * box_height
                aspect_ratio = box_height / box_width if box_width > 0 else 0
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2
                
                is_valid = True
                
                if aspect_ratio < 1.3 or aspect_ratio > 3.5:
                    is_valid = False
                if y1 < h * 0.1:
                    is_valid = False
                min_area = (w * h) * 0.20
                if box_area < min_area:
                    is_valid = False
                if conf < 0.5:
                    is_valid = False
                distance_from_center_x = abs(center_x - w/2)
                if distance_from_center_x > w * 0.4:
                    is_valid = False
                if y2 < h * 0.7:
                    is_valid = False
                
                if is_valid:
                    valid_persons.append((box_area, i, y1, center_y, conf))
        
        if len(valid_persons) > 0:
            valid_persons.sort(key=lambda x: (x[4], x[0]), reverse=True)
            count_person = 1
        else:
            count_person = 0
            
        count_phone = detected_classes.count(67.0)

        history_person.append(count_person)
        history_phone.append(count_phone)

        if count_person > max_people_detected:
            max_people_detected = count_person
        
        if count_phone > 0:
            total_phone_frames += 1

        # FACE MESH DETECTION
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_results = face_mesh.process(rgb_frame)
        
        gaze_status = "NORMAL"
        head_status = "NORMAL"
        is_gaze_away = False
        is_head_turned = False
        is_blinking = False
        
        if face_results.multi_face_landmarks:
            face_landmarks = face_results.multi_face_landmarks[0].landmark
            
            # BLINK DETECTION
            left_eye_landmarks = [
                face_landmarks[159], face_landmarks[145], face_landmarks[158],
                face_landmarks[153], face_landmarks[33], face_landmarks[133]
            ]
            right_eye_landmarks = [
                face_landmarks[386], face_landmarks[374], face_landmarks[385],
                face_landmarks[380], face_landmarks[362], face_landmarks[263]
            ]
            
            left_ear = calculate_eye_aspect_ratio(left_eye_landmarks, w, h)
            right_ear = calculate_eye_aspect_ratio(right_eye_landmarks, w, h)
            avg_ear = (left_ear + right_ear) / 2
            
            if avg_ear < EYE_AR_THRESHOLD:
                blink_consecutive_counter += 1
                is_blinking = True
            else:
                blink_consecutive_counter = 0
                is_blinking = False
            
            # GAZE TRACKING
            if blink_consecutive_counter <= BLINK_CONSECUTIVE_FRAMES:
                left_eye = [
                    face_landmarks[33], face_landmarks[133], face_landmarks[159],
                    face_landmarks[145], face_landmarks[468]
                ]
                right_eye = [
                    face_landmarks[362], face_landmarks[263], face_landmarks[386],
                    face_landmarks[374], face_landmarks[473]
                ]
                
                left_h_ratio, left_v_ratio = calculate_gaze_ratio(left_eye, w, h)
                right_h_ratio, right_v_ratio = calculate_gaze_ratio(right_eye, w, h)
                
                avg_h_ratio = (left_h_ratio + right_h_ratio) / 2
                avg_v_ratio = (left_v_ratio + right_v_ratio) / 2
                
                # UPDATE HEATMAP
                gaze_heatmap.update(avg_h_ratio, avg_v_ratio)
                
                # CALIBRATION
                if not gaze_calibrated and frame_count <= CALIBRATION_FRAME_COUNT:
                    h_diff = abs(left_h_ratio - right_h_ratio)
                    v_diff = abs(left_v_ratio - right_v_ratio)
                    
                    if h_diff < GAZE_CONSISTENCY_THRESHOLD and v_diff < GAZE_CONSISTENCY_THRESHOLD:
                        gaze_calibration_frames.append((avg_h_ratio, avg_v_ratio))
                    
                    if frame_count == CALIBRATION_FRAME_COUNT and len(gaze_calibration_frames) > 20:
                        h_ratios = [h for h, v in gaze_calibration_frames]
                        v_ratios = [v for h, v in gaze_calibration_frames]
                        baseline_h = np.median(h_ratios)
                        baseline_v = np.median(v_ratios)
                        gaze_calibrated = True
                        print(f"\n✓ Gaze calibrated! Baseline H:{baseline_h:.3f} V:{baseline_v:.3f}")
                    
                    gaze_status = "CALIBRATING..."
                    is_gaze_away = False
                else:
                    if gaze_calibrated and len(gaze_calibration_frames) > 0:
                        h_ratios = [h for h, v in gaze_calibration_frames]
                        v_ratios = [v for h, v in gaze_calibration_frames]
                        baseline_h = np.median(h_ratios)
                        baseline_v = np.median(v_ratios)
                    else:
                        baseline_h = 0.5
                        baseline_v = 0.5
                    
                    h_diff_from_baseline = abs(avg_h_ratio - baseline_h)
                    v_diff_from_baseline = abs(avg_v_ratio - baseline_v)
                    
                    h_away = h_diff_from_baseline > GAZE_AWAY_THRESHOLD
                    v_away = v_diff_from_baseline > GAZE_VERTICAL_THRESHOLD
                    
                    left_right_h_diff = abs(left_h_ratio - right_h_ratio)
                    left_right_v_diff = abs(left_v_ratio - right_v_ratio)
                    
                    if left_right_h_diff > GAZE_CONSISTENCY_THRESHOLD or left_right_v_diff > GAZE_CONSISTENCY_THRESHOLD:
                        h_away = False
                        v_away = False
                    
                    if h_away or v_away:
                        is_gaze_away = True
                        directions = []
                        
                        if avg_h_ratio < baseline_h - GAZE_AWAY_THRESHOLD:
                            directions.append("LEFT")
                        elif avg_h_ratio > baseline_h + GAZE_AWAY_THRESHOLD:
                            directions.append("RIGHT")
                        
                        if avg_v_ratio < baseline_v - GAZE_VERTICAL_THRESHOLD:
                            directions.append("UP")
                        elif avg_v_ratio > baseline_v + GAZE_VERTICAL_THRESHOLD:
                            directions.append("DOWN")
                        
                        gaze_status = f"LOOKING {'/'.join(directions)}"
                    else:
                        gaze_status = "NORMAL"
                
                history_gaze.append(avg_h_ratio)
                
                if not is_blinking:
                    for eye_center_idx in [468, 473]:
                        iris = face_landmarks[eye_center_idx]
                        iris_x, iris_y = int(iris.x * w), int(iris.y * h)
                        color = (0, 255, 0) if not is_gaze_away else (0, 0, 255)
                        cv2.circle(frame, (iris_x, iris_y), 3, color, -1)
            else:
                history_gaze.append(0.5)
                gaze_status = "BLINKING"
                is_gaze_away = False
            
            # HEAD POSE ESTIMATION
            try:
                pitch, yaw, roll = calculate_head_pose(face_landmarks, w, h)
                
                # UPDATE HEAD HEATMAP
                head_h_normalized = (yaw + 45) / 90
                head_v_normalized = (pitch + 30) / 60
                head_heatmap.update(head_h_normalized, head_v_normalized)
                
                yaw_turned = abs(yaw) > HEAD_YAW_THRESHOLD
                pitch_turned = abs(pitch) > HEAD_PITCH_THRESHOLD
                
                if yaw_turned or pitch_turned:
                    is_head_turned = True
                    direction = []
                    if yaw > HEAD_YAW_THRESHOLD:
                        direction.append("RIGHT")
                    elif yaw < -HEAD_YAW_THRESHOLD:
                        direction.append("LEFT")
                    if pitch > HEAD_PITCH_THRESHOLD:
                        direction.append("DOWN")
                    elif pitch < -HEAD_PITCH_THRESHOLD:
                        direction.append("UP")
                    head_status = f"HEAD TURNED {'/'.join(direction)} (Y:{int(yaw)}° P:{int(pitch)}°)"
                else:
                    head_status = f"NORMAL (Y:{int(yaw)}° P:{int(pitch)}°)"
                
                history_head_pose.append((pitch, yaw, roll))
                
                left_temple = face_landmarks[234]
                right_temple = face_landmarks[454]
                forehead = face_landmarks[10]
                chin = face_landmarks[152]
                
                pts = np.array([
                    [left_temple.x * w, forehead.y * h],
                    [right_temple.x * w, forehead.y * h],
                    [right_temple.x * w, chin.y * h],
                    [left_temple.x * w, chin.y * h]
                ], np.int32)
                
                color = (0, 255, 0) if not is_head_turned else (0, 0, 255)
                cv2.polylines(frame, [pts], True, color, 2)
                
                nose_tip = face_landmarks[1]
                nose_2d = (int(nose_tip.x * w), int(nose_tip.y * h))
                
                arrow_length = 80
                end_x = int(nose_2d[0] + arrow_length * np.sin(np.radians(yaw)))
                end_y = int(nose_2d[1] - arrow_length * np.sin(np.radians(pitch)))
                
                cv2.arrowedLine(frame, nose_2d, (end_x, end_y), color, 3, tipLength=0.3)
                cv2.circle(frame, nose_2d, 5, (255, 255, 0), -1)
                
            except Exception as e:
                head_status = "NORMAL"
                pass
        
        else:
            history_gaze.append(0.5)
            gaze_status = "NORMAL"
        
        gaze_away_buffer.append(1 if is_gaze_away else 0)
        head_turned_buffer.append(1 if is_head_turned else 0)
        
        gaze_away_percentage = sum(gaze_away_buffer) / len(gaze_away_buffer) if len(gaze_away_buffer) > 0 else 0
        head_turned_percentage = sum(head_turned_buffer) / len(head_turned_buffer) if len(head_turned_buffer) > 0 else 0
        
        is_gaze_suspicious = gaze_away_percentage > 0.5
        is_head_suspicious = head_turned_percentage > 0.5
        
        if is_gaze_away:
            gaze_away_frames += 1
        if is_head_turned:
            head_turned_frames += 1

        annotated_frame = r.plot()
        is_suspicious = False
        suspicious_labels = []
        
        if count_person > 1:
            is_suspicious = True
            suspicious_labels.append(f"Multiple People ({count_person})")
            cv2.putText(annotated_frame, "ALERT: MULTIPLE PEOPLE", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        if count_phone > 0:
            is_suspicious = True
            suspicious_labels.append("Phone Detected")
            cv2.putText(annotated_frame, "ALERT: PHONE", (10, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        if is_gaze_away:
            if is_gaze_suspicious:
                is_suspicious = True
                suspicious_labels.append(gaze_status)
            cv2.putText(annotated_frame, f"WARNING: {gaze_status}", (10, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        
        if is_head_turned:
            if is_head_suspicious:
                is_suspicious = True
                suspicious_labels.append(head_status)
            cv2.putText(annotated_frame, f"WARNING: {head_status}", (10, 120), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        
        status_text = f"Frame: {frame_count} | Person: {count_person} | Gaze Away: {gaze_away_percentage*100:.0f}% | Head Turn: {head_turned_percentage*100:.0f}%"
        cv2.putText(annotated_frame, status_text, (10, h - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        if is_suspicious and cooldown_timer == 0:
            filename = f"{SAVE_DIR}/suspicious_{frame_count}.jpg"
            cv2.imwrite(filename, frame) 
            
            evidence_type = "gaze"
            if count_person > 1:
                evidence_type = "multiple_person"
            elif count_phone > 0:
                evidence_type = "phone"
            elif is_head_suspicious:
                evidence_type = "head_pose"
            elif is_gaze_suspicious:
                evidence_type = "gaze"
            
            suspicious_frames_data.append((
                frame.copy(), 
                " | ".join(suspicious_labels), 
                frame_count,
                evidence_type
            ))
            cooldown_timer = 30
        
        if cooldown_timer > 0:
            cooldown_timer -= 1

        cv2.imshow("Advanced Interview Monitor", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("\nForce stop by user.")

finally:
    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()

    # FINAL REPORT
    phone_duration_sec = total_phone_frames / fps
    gaze_away_duration = gaze_away_frames / fps
    head_turned_duration = head_turned_frames / fps
    
    print("\n" + "="*60)
    print("ADVANCED INTERVIEW INTEGRITY REPORT")
    print("="*60)
    
    is_clean = (max_people_detected <= 1) and \
               (total_phone_frames == 0) and \
               (gaze_away_frames < fps * 3) and \
               (head_turned_frames < fps * 3)

    print(f"1. Max People Detected          : {max_people_detected}")
    print(f"2. Phone Visibility Duration    : {phone_duration_sec:.2f} seconds")
    print(f"3. Gaze Away Duration           : {gaze_away_duration:.2f} seconds")
    print(f"4. Head Turned Away Duration    : {head_turned_duration:.2f} seconds")
    print(f"5. Total Frames Processed       : {frame_count}")
    print(f"6. Suspicious Frames Captured   : {len(suspicious_frames_data)}")
    
    # HEATMAP ANALYSIS
    print("\n" + "="*60)
    print("BEHAVIORAL HEATMAP ANALYSIS")
    print("="*60)
    
    gaze_class = gaze_heatmap.classify_report()
    head_class = head_heatmap.classify_report()
    
    print(f"\n🎯 GAZE ANALYSIS: {gaze_class}")
    gaze_stats = gaze_heatmap.get_report()
    for zone, pct in sorted(gaze_stats.items(), key=lambda x: x[1], reverse=True):
        print(f"   {zone:<15}: {pct:>5.1f}%")
    
    print(f"\n📍 HEAD ORIENTATION: {head_class}")
    head_stats = head_heatmap.get_report()
    for zone, pct in sorted(head_stats.items(), key=lambda x: x[1], reverse=True):
        print(f"   {zone:<15}: {pct:>5.1f}%")
    
    print("\n--- DETAIL ANALYSIS ---")
    print(f"Gaze Away Frames                : {gaze_away_frames} frames ({gaze_away_duration:.1f}s)")
    print(f"Head Turned Frames              : {head_turned_frames} frames ({head_turned_duration:.1f}s)")
    
    # BEHAVIORAL SUMMARY
    print("\n" + "="*60)
    print("BEHAVIORAL SUMMARY")
    print("="*60)
    
    risk_factors = []
    if max_people_detected > 1:
        risk_factors.append("Multiple people detected")
    if total_phone_frames > 0:
        risk_factors.append(f"Phone visible ({phone_duration_sec:.1f}s)")
    if gaze_stats.get("Center", 0) < 50:
        risk_factors.append(f"Poor center focus ({gaze_stats.get('Center', 0):.1f}%)")
    if head_stats.get("Center", 0) < 50:
        risk_factors.append(f"Head frequently turned away ({head_stats.get('Center', 0):.1f}%)")
    
    if len(risk_factors) == 0:
        risk_level = "LOW"
        risk_color = "🟢"
    elif len(risk_factors) <= 2:
        risk_level = "MEDIUM"
        risk_color = "🟡"
    else:
        risk_level = "HIGH"
        risk_color = "🔴"
    
    print(f"\n{risk_color} RISK LEVEL: {risk_level}")
    
    if len(risk_factors) > 0:
        print("\n⚠️  Risk Factors Identified:")
        for i, factor in enumerate(risk_factors, 1):
            print(f"   {i}. {factor}")
    else:
        print("\n✅ No significant risk factors detected")
    
    # Behavioral Insights
    print("\n💡 Behavioral Insights:")
    insights = []
    
    center_gaze = gaze_stats.get("Center", 0)
    if center_gaze >= 85:
        insights.append("Excellent attention and focus throughout the interview")
    elif center_gaze >= 70:
        insights.append("Good eye contact with occasional natural breaks")
    elif center_gaze >= 50:
        insights.append("Inconsistent eye contact - candidate may be nervous or distracted")
    else:
        insights.append("Poor eye contact - possible reading from notes or lack of confidence")
    
    if gaze_stats.get("Bottom-Center", 0) > 15 or gaze_stats.get("Bottom-Left", 0) > 10:
        insights.append("⚠️ Frequent downward gaze detected - may indicate reading notes")
    
    if gaze_stats.get("Left", 0) + gaze_stats.get("Mid-Left", 0) > 20:
        insights.append("⚠️ Frequent left-side gaze - possible external reference material")
    
    if gaze_stats.get("Right", 0) + gaze_stats.get("Mid-Right", 0) > 20:
        insights.append("⚠️ Frequent right-side gaze - possible secondary screen or notes")
    
    if head_stats.get("Center", 0) >= 70:
        insights.append("Head position stable and centered - shows confidence")
    elif head_stats.get("Center", 0) < 50:
        insights.append("⚠️ Head frequently turned away - may indicate distraction")
    
    for insight in insights:
        print(f"   • {insight}")
    
    if is_clean:
        print("\n[RESULT]: ✓ Interview PASSED - No significant issues detected")
    else:
        print(f"\n[RESULT]: ✗ SUSPICIOUS ACTIVITY DETECTED")
        
        issues = []
        if max_people_detected > 1:
            issues.append(f"Multiple people detected ({max_people_detected})")
        if total_phone_frames > 0:
            issues.append(f"Phone visible for {phone_duration_sec:.1f}s")
        if gaze_away_frames >= fps * 3:
            issues.append(f"Gaze away for {gaze_away_duration:.1f}s (limit: 3s)")
        if head_turned_frames >= fps * 3:
            issues.append(f"Head turned for {head_turned_duration:.1f}s (limit: 3s)")
        
        for i, issue in enumerate(issues, 1):
            print(f"          {i}. {issue}")
        
        print(f"\n          Evidence saved in '{SAVE_DIR}' folder")

    # VISUALIZATION
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(26, 16))

    gs = GridSpec(
        nrows=4, 
        ncols=6, 
        figure=fig, 
        height_ratios=[1, 1, 0.6, 0.8],
        hspace=0.45,
        wspace=0.25
    )

    plt.subplots_adjust(top=0.92, bottom=0.04, left=0.04, right=0.96)

    fig.suptitle(
        "Interview Monitoring Evidence Report", 
        fontsize=36, 
        fontweight='heavy',
        y=0.97
    )

    # GRAPH 1 - OBJECT DETECTION
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(history_person, linewidth=3, label='Person Count', color='#1f77b4')
    ax1.plot(history_phone, linewidth=3, linestyle='--', label='Phone Count', color='#ff7f0e')
    ax1.set_ylabel("Count", fontsize=14, fontweight='bold')
    ax1.set_xlabel("Frame Time", fontsize=14, fontweight='bold')
    ax1.set_title("Object Detection Over Time", fontsize=22, pad=15, loc='center', fontweight='bold')
    ax1.legend(fontsize=12, loc='upper right', frameon=True, shadow=True)
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.set_xlim(left=0)
    max_obj = max(max(history_person, default=1), max(history_phone, default=1))
    ax1.set_ylim(-0.1, max_obj + 0.5)

    # GRAPH 2 - GAZE ANALYSIS
    ax2 = fig.add_subplot(gs[1, :])
    ax2.plot(history_gaze, linewidth=2.5, label='Gaze Ratio', color='#2ca02c')
    ax2.axhline(0.5, linestyle='--', linewidth=2, color='gray', label='Center', alpha=0.7)
    ax2.axhline(0.5 + GAZE_AWAY_THRESHOLD, linestyle=':', color='red', linewidth=1.5, alpha=0.5)
    ax2.axhline(0.5 - GAZE_AWAY_THRESHOLD, linestyle=':', color='red', linewidth=1.5, alpha=0.5)
    ax2.set_ylabel("Gaze Ratio", fontsize=14, fontweight='bold')
    ax2.set_xlabel("Frame Time", fontsize=14, fontweight='bold')
    ax2.set_title("Gaze Direction Analysis", fontsize=22, pad=15, loc='center', fontweight='bold')
    ax2.set_ylim(0.2, 0.8)
    ax2.legend(fontsize=12, loc='upper right', frameon=True, shadow=True)
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.set_xlim(left=0)

    # HEATMAPS
    gaze_heatmap_img = gaze_heatmap.get_visual()
    head_heatmap_img = head_heatmap.get_visual()
    
    ax_gaze_heat = fig.add_subplot(gs[2, 0:3])
    ax_gaze_heat.imshow(cv2.cvtColor(gaze_heatmap_img, cv2.COLOR_BGR2RGB))
    ax_gaze_heat.set_title(f"Gaze Heatmap\n{gaze_class}", 
                          fontsize=14, fontweight='bold', color='darkblue', pad=10)
    ax_gaze_heat.axis('off')
    
    ax_head_heat = fig.add_subplot(gs[2, 3:6])
    ax_head_heat.imshow(cv2.cvtColor(head_heatmap_img, cv2.COLOR_BGR2RGB))
    ax_head_heat.set_title(f"Head Orientation Heatmap\n{head_class}", 
                          fontsize=14, fontweight='bold', color='darkgreen', pad=10)
    ax_head_heat.axis('off')

    # EVIDENCE PHOTOS
    if len(suspicious_frames_data) > 0:
        display_limit = min(len(suspicious_frames_data), 6)
        
        evidence_categories = {}
        for item in suspicious_frames_data:
            if len(item) == 4:
                img, label, f_idx, cat = item
            else:
                img, label, f_idx = item
                cat = "gaze"
            
            if cat not in evidence_categories:
                evidence_categories[cat] = []
            evidence_categories[cat].append((img, label, f_idx, cat))
        
        selected_evidence = []
        for category in ['multiple_person', 'phone', 'head_pose', 'gaze']:
            if category in evidence_categories:
                selected_evidence.extend(evidence_categories[category][:2])
        
        if len(selected_evidence) < display_limit:
            for item_tuple in suspicious_frames_data:
                if len(item_tuple) == 4:
                    img, label, f_idx, cat = item_tuple
                else:
                    img, label, f_idx = item_tuple
                    cat = "gaze"
                
                full_item = (img, label, f_idx, cat)
                if full_item not in selected_evidence:
                    selected_evidence.append(full_item)
                if len(selected_evidence) >= display_limit:
                    break
        
        for i in range(min(len(selected_evidence), 6)):
            if len(selected_evidence[i]) == 4:
                img, label, f_idx, cat = selected_evidence[i]
            else:
                img, label, f_idx = selected_evidence[i]
                cat = "gaze"
            
            ax_img = fig.add_subplot(gs[3, i])
            ax_img.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            
            category_label = cat.replace('_', ' ').upper()
            title_colors = {
                'multiple_person': '#8B0000',
                'phone': '#DC143C',
                'head_pose': '#FF4500',
                'gaze': '#FF6347'
            }
            title_color = title_colors.get(cat, '#FF0000')
            
            ax_img.set_title(
                f"[{category_label}]\nFrame {f_idx}",
                fontsize=11,
                fontweight='bold',
                color=title_color,
                pad=10
            )
            ax_img.set_xticks([])
            ax_img.set_yticks([])
            
            for spine in ax_img.spines.values():
                spine.set_edgecolor('red')
                spine.set_linewidth(2.5)
    else:
        ax_summary = fig.add_subplot(gs[3, 1:5])
        ax_summary.axis('off')
        summary_text = f"""
        ✅ INTERVIEW CLEAN
        
        Duration: {frame_count/fps:.1f}s | Person: {max_people_detected}
        Phone: {phone_duration_sec:.1f}s | Gaze Away: {gaze_away_duration:.1f}s
        Head Turned: {head_turned_duration:.1f}s
        
        Gaze: {gaze_class}
        Head: {head_class}
        Risk Level: {risk_level}
        
        Status: ✓ PASSED
        """
        ax_summary.text(0.5, 0.5, summary_text, 
                       ha='center', va='center', 
                       fontsize=14, fontweight='bold',
                       bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.9, pad=1.5))

    report_path = f"{SAVE_DIR}/analysis_report_final.png"
    plt.savefig(report_path, dpi=200, bbox_inches='tight')
    print(f"\n📊 Visual report saved: {report_path}")
    
    cv2.imwrite(f"{SAVE_DIR}/heatmap_gaze.png", gaze_heatmap_img)
    cv2.imwrite(f"{SAVE_DIR}/heatmap_head.png", head_heatmap_img)
    print(f"🔥 Heatmaps saved: {SAVE_DIR}/heatmap_*.png")
    
    plt.show()
    
    print("\n" + "="*60)
    print("✅ Monitoring completed successfully!")
    print("="*60)