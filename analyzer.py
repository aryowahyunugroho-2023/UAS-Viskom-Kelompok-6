import cv2
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ultralytics import YOLO
import mediapipe as mp
import numpy as np
from collections import deque
from matplotlib.gridspec import GridSpec


# --- KONFIGURASI CONSTANTS ---
CONF_THRESHOLD = 0.85
SAVE_DIR = "suspicious_evidence"
os.makedirs(SAVE_DIR, exist_ok=True)

# Thresholds (Disesuaikan untuk logika baru 0.0 - 1.0)
GAZE_AWAY_THRESHOLD = 0.15     # Deviasi dari baseline
GAZE_VERTICAL_THRESHOLD = 0.15 
HEAD_YAW_THRESHOLD = 20        # Derajat (untuk alert text)
HEAD_PITCH_THRESHOLD = 10      # Derajat (untuk alert text)
SUSPICIOUS_DURATION = 2
EYE_AR_THRESHOLD = 0.22
BLINK_CONSECUTIVE_FRAMES = 3
GAZE_CONSISTENCY_THRESHOLD = 0.18

# Multi-Face Config
MAX_ALLOWED_FACES = 1

# ==== LANDMARKS CONFIG (DARI KODE REFERENSI) ====
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10]
NOSE_TIP = [1]
RIGHT_EYE_LOOP = [33, 246, 161, 159, 157, 173, 133, 155, 153, 145, 163, 7]
LEFT_EYE_LOOP = [263, 466, 388, 386, 384, 398, 362, 382, 380, 374, 390, 249]
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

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

        # === LOGIKA ZONA RATIO DARI KODE (TOLERANSI) ===
        x_threshold = 0.5
        y_threshold = 0.5
        x_tol_left = 0.07
        x_tol_right = 0.07
        y_tol_up = 0.06
        y_tol_down = 0.07

        col = "Left" if nx <= x_threshold - x_tol_left else ("Right" if nx > x_threshold + x_tol_right else "Center")
        row = "Top" if ny < y_threshold - y_tol_up else ("Bottom" if ny >= y_threshold + y_tol_down else "Mid")
        
        zone_name = f"{row}-{col}" if row != "Mid" or col != "Center" else "Center"
        if zone_name in self.zone_counts:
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

    def get_report(self):
        total = sum(self.zone_counts.values())
        if total == 0:
            return {}
        stats = {}
        for zone, count in self.zone_counts.items():
            pct = (count / total) * 100
            stats[zone] = round(pct, 1)
        return stats
    
    def classify_report(self, mode="gaze"):
        total = sum(self.zone_counts.values())
        if total == 0:
            return "No Data"
        center_count = self.zone_counts.get("Center", 0)
        center_ratio = center_count / total

        if mode == "head":
            if center_ratio >= 0.85: return "Excellent Head Pose"
            elif center_ratio >= 0.7: return "Stable Head Pose"
            elif center_ratio >= 0.5: return "Inconsistent Head Pose"
            else: return "Unstable / Distracted"
        else:
            if center_ratio >= 0.85: return "Excellent Eye Contact"
            elif center_ratio >= 0.7: return "Good Eye Contact"
            elif center_ratio >= 0.5: return "Inconsistent Eye Contact"
            else: return "Poor Eye Contact"
        
    def get_dominant_zone(self):
        if not self.zone_counts:
            return "N/A"
        return max(self.zone_counts, key=self.zone_counts.get)

# === HELPER FUNCTIONS ===

# Helper Baru (Untuk Heatmap)
def get_xy(face_landmarks, id, w, h):
    lm = face_landmarks.landmark[id]
    return int(lm.x * w), int(lm.y * h)

def calculate_normalized_ratio(boundary_center, boundary_radius, target_point):
    bx, by = boundary_center
    tx, ty = target_point
    r = boundary_radius
    if r == 0: return 0.5, 0.5

    x_min, x_max = bx - r, bx + r
    y_min, y_max = by - r, by + r

    norm_x = (tx - x_min) / (x_max - x_min)
    norm_y = (ty - y_min) / (y_max - y_min)

    return max(0.0, min(1.0, norm_x)), max(0.0, min(1.0, norm_y))

# Helper Lama (Untuk Alert Text & Logic Streamlit)
def calculate_eye_aspect_ratio(eye_landmarks, frame_width, frame_height):
    try:
        top1, bottom1 = eye_landmarks[0], eye_landmarks[1]
        top2, bottom2 = eye_landmarks[2], eye_landmarks[3]
        left, right = eye_landmarks[4], eye_landmarks[5]
        v1 = abs((top1.y * frame_height) - (bottom1.y * frame_height))
        v2 = abs((top2.y * frame_height) - (bottom2.y * frame_height))
        h = abs((right.x * frame_width) - (left.x * frame_width))
        return (v1 + v2) / (2.0 * h) if h != 0 else 0.3
    except:
        return 0.3

def count_eyes_in_frame(face_landmarks_list, frame_width, frame_height):
    total_eyes = 0
    eye_positions = []
    for face_landmarks in face_landmarks_list:
        left_eye_indices = [159, 145, 158, 153, 33, 133]
        right_eye_indices = [386, 374, 385, 380, 362, 263]
        left_eye_lm = [face_landmarks.landmark[i] for i in left_eye_indices]
        right_eye_lm = [face_landmarks.landmark[i] for i in right_eye_indices]
        
        left_ear = calculate_eye_aspect_ratio(left_eye_lm, frame_width, frame_height)
        right_ear = calculate_eye_aspect_ratio(right_eye_lm, frame_width, frame_height)
        
        if left_ear > 0.1:
            total_eyes += 1
            idx = 33
            pos_x = int(face_landmarks.landmark[idx].x * frame_width)
            pos_y = int(face_landmarks.landmark[idx].y * frame_height)
            eye_positions.append((pos_x, pos_y))
        if right_ear > 0.1:
            total_eyes += 1
            idx = 263
            pos_x = int(face_landmarks.landmark[idx].x * frame_width)
            pos_y = int(face_landmarks.landmark[idx].y * frame_height)
            eye_positions.append((pos_x, pos_y))
    return total_eyes, eye_positions

def calculate_head_pose_angles(face_landmarks, frame_width, frame_height):
    """
    Logika lama untuk menghitung SUDUT (Yaw/Pitch) demi keperluan ALERT Text.
    Heatmap menggunakan logika baru (Ratio).
    """
    left_temple = face_landmarks.landmark[234]
    right_temple = face_landmarks.landmark[454]
    nose_tip = face_landmarks.landmark[1]
    chin = face_landmarks.landmark[152]
    forehead = face_landmarks.landmark[10]
    left_eye = face_landmarks.landmark[33]
    right_eye = face_landmarks.landmark[263]
    
    left_x, right_x = left_temple.x * frame_width, right_temple.x * frame_width
    nose_x = nose_tip.x * frame_width
    forehead_y, chin_y = forehead.y * frame_height, chin.y * frame_height
    nose_y = nose_tip.y * frame_height
    
    face_width = right_x - left_x if (right_x - left_x) != 0 else 1
    face_center_x = (left_x + right_x) / 2
    nose_offset = nose_x - face_center_x
    normalized_offset = nose_offset / (face_width / 2)
    yaw = normalized_offset * 45
    
    face_height = chin_y - forehead_y if (chin_y - forehead_y) != 0 else 1
    expected_nose_y = forehead_y + (face_height * 0.6)
    nose_vertical_offset = nose_y - expected_nose_y
    normalized_vertical = nose_vertical_offset / (face_height / 2)
    pitch = normalized_vertical * 30
    
    left_eye_y, right_eye_y = left_eye.y * frame_height, right_eye.y * frame_height
    eye_height_diff = right_eye_y - left_eye_y
    eye_distance = right_x - (left_eye.x * frame_width)
    
    roll = np.degrees(np.arctan(eye_height_diff / eye_distance)) if eye_distance != 0 else 0
    return pitch, yaw, roll

# === MAIN ANALYZER CLASS ===
class InterviewAnalyzer:
    def __init__(self, model_path="mobile_phone.pt"):
        print(f"Loading models...")
        self.model = YOLO(model_path)
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=5, 
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.reset_data()

    def reset_data(self):
        self.history_face_count = []
        self.history_eye_count = []
        self.history_phone = []
        self.history_gaze = []
        self.history_head_pose = []
        self.suspicious_frames_data = [] 
        self.phone_evidence = [] 

        self.phone_cooldown = 0
        self.max_faces_detected = 0
        self.max_eyes_detected = 0
        self.total_phone_frames = 0
        self.gaze_away_frames = 0
        self.head_turned_frames = 0
        self.frame_count = 0
        self.cooldown_timer = 0
        self.gaze_away_buffer = deque(maxlen=30)
        self.head_turned_buffer = deque(maxlen=30)
        self.blink_consecutive_counter = 0
        self.gaze_calibration_frames = []
        self.gaze_calibrated = False

        self.gaze_heatmap = HeatmapAccumulator(400, 400)
        self.head_heatmap = HeatmapAccumulator(400, 400)

    def process_video(self, video_source):
        self.reset_data()
        cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            print("Error: Video source not found.")
            return

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0 or fps is None: fps = 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        self.gaze_away_buffer = deque(maxlen=int(fps * SUSPICIOUS_DURATION))
        self.head_turned_buffer = deque(maxlen=int(fps * SUSPICIOUS_DURATION))
        CALIBRATION_FRAME_COUNT = int(fps * 2) 

        while True:
            ret, frame = cap.read()
            if not ret: break

            self.frame_count += 1
            h, w = frame.shape[:2]

            # YOLO (Phone Only)
            results = self.model.predict(frame, conf=CONF_THRESHOLD, classes=[0], verbose=False)
            r = results[0]
            detected_classes = r.boxes.cls.tolist()
            count_phone = detected_classes.count(0)
            self.history_phone.append(count_phone)
            if count_phone > 0: self.total_phone_frames += 1

            # FACE MESH
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_results = self.face_mesh.process(rgb_frame)
            
            if count_phone > 0 and self.phone_cooldown == 0:
                # Simpan frame, Label, dan Nomor Frame
                if len(self.phone_evidence) < 4:
                    self.phone_evidence.append((frame.copy(), "Phone Detected", self.frame_count))
                    self.phone_cooldown = 50 # Cooldown 50 frame (~1.5 detik) biar ga duplikat
            
            if self.phone_cooldown > 0:
                self.phone_cooldown -= 1
            
            num_faces = 0
            total_eyes = 0
            eye_positions = []
            
            # Default Status
            gaze_status = "NORMAL"
            head_status = "NORMAL"
            is_gaze_away = False
            is_head_turned = False
            is_multi_face = False
            is_multi_eye = False
            
            if face_results.multi_face_landmarks:
                # Multi-face/Eye Detection
                num_faces = len(face_results.multi_face_landmarks)
                total_eyes, eye_positions = count_eyes_in_frame(face_results.multi_face_landmarks, w, h)
                self.max_faces_detected = max(self.max_faces_detected, num_faces)
                self.max_eyes_detected = max(self.max_eyes_detected, total_eyes)
                
                if num_faces > MAX_ALLOWED_FACES: is_multi_face = True
                if total_eyes > 2: is_multi_eye = True

                # Visualisasi Mata
                eye_color = (0, 0, 255) if is_multi_eye else (0, 255, 0)
                for (ex, ey) in eye_positions:
                    cv2.circle(frame, (ex, ey), 4, eye_color, -1)

                # --- UTAMA: PROSES WAJAH INDEX 0 UNTUK GAZE & HEAD ---
                face_landmarks = face_results.multi_face_landmarks[0] # Object Landmark
                
                # HEAD TRACKING
                # Hitung oval wajah
                face_oval_points = np.array([get_xy(face_landmarks, i, w, h) for i in FACE_OVAL])
                (head_cx, head_cy), head_radius = cv2.minEnclosingCircle(face_oval_points)
                nose_pt = get_xy(face_landmarks, 1, w, h)
                
                head_sensitivity = head_radius * 0.8
                # head_ratio = (norm_x, norm_y)
                head_ratio = calculate_normalized_ratio((head_cx, head_cy), head_sensitivity, nose_pt)
                
                # Update Heatmap dengan ratio baru
                self.head_heatmap.update(head_ratio[0], head_ratio[1])

                # GAZE TRACKING
                # Left Eye
                l_eye_pts = np.array([get_xy(face_landmarks, i, w, h) for i in LEFT_EYE_LOOP])
                (le_cx, le_cy), le_rad = cv2.minEnclosingCircle(l_eye_pts)
                l_iris_pts = np.array([get_xy(face_landmarks, i, w, h) for i in LEFT_IRIS])
                (li_cx, li_cy), _ = cv2.minEnclosingCircle(l_iris_pts)
                
                # Right Eye
                r_eye_pts = np.array([get_xy(face_landmarks, i, w, h) for i in RIGHT_EYE_LOOP])
                (re_cx, re_cy), re_rad = cv2.minEnclosingCircle(r_eye_pts)
                r_iris_pts = np.array([get_xy(face_landmarks, i, w, h) for i in RIGHT_IRIS])
                (ri_cx, ri_cy), _ = cv2.minEnclosingCircle(r_iris_pts)

                lx, ly = calculate_normalized_ratio((le_cx, le_cy), le_rad, (li_cx, li_cy))
                rx, ry = calculate_normalized_ratio((re_cx, re_cy), re_rad, (ri_cx, ri_cy))
                
                # Avg Gaze Ratio (0.0 - 1.0)
                avg_h = (lx + rx) / 2
                avg_v = (ly + ry) / 2
                
                # Update Heatmap
                self.gaze_heatmap.update(avg_h, avg_v)

                # BLINK DETECTION
                # Hitung manual EAR karena calculate_eye_aspect_ratio butuh format list
                try:
                    left_eye_lms = [face_landmarks.landmark[i] for i in [159, 145, 158, 153, 33, 133]]
                    right_eye_lms = [face_landmarks.landmark[i] for i in [386, 374, 385, 380, 362, 263]]
                    left_ear = calculate_eye_aspect_ratio(left_eye_lms, w, h)
                    right_ear = calculate_eye_aspect_ratio(right_eye_lms, w, h)
                    avg_ear = (left_ear + right_ear) / 2
                    is_blinking = avg_ear < EYE_AR_THRESHOLD
                except:
                    is_blinking = False

                if is_blinking: self.blink_consecutive_counter += 1
                else: self.blink_consecutive_counter = 0

                # LOGIKA ALERT
                if num_faces == 1 and self.blink_consecutive_counter <= BLINK_CONSECUTIVE_FRAMES:
                    # Calibration Logic
                    if not self.gaze_calibrated and self.frame_count <= CALIBRATION_FRAME_COUNT:
                         # Cek konsistensi mata kiri & kanan (lx vs rx)
                         if abs(lx - rx) < GAZE_CONSISTENCY_THRESHOLD:
                            self.gaze_calibration_frames.append((avg_h, avg_v))
                         if self.frame_count == CALIBRATION_FRAME_COUNT:
                             if self.gaze_calibration_frames:
                                 self.baseline_h = np.median([x[0] for x in self.gaze_calibration_frames])
                                 self.baseline_v = np.median([x[1] for x in self.gaze_calibration_frames])
                                 self.gaze_calibrated = True
                             else:
                                 self.baseline_h, self.baseline_v = 0.5, 0.5
                                 self.gaze_calibrated = True
                         gaze_status = "CALIB"
                    
                    elif self.gaze_calibrated:
                        h_diff = abs(avg_h - self.baseline_h)
                        v_diff = abs(avg_v - self.baseline_v)
                        # Thresholding untuk status
                        is_gaze_away = (h_diff > GAZE_AWAY_THRESHOLD) or (v_diff > GAZE_VERTICAL_THRESHOLD)
                        if is_gaze_away: gaze_status = "AWAY"
                        
                    self.history_gaze.append(avg_h)
                    
                    # Draw Iris Points
                    if not is_blinking:
                        # Draw center iris
                        cv2.circle(frame, (int(li_cx), int(li_cy)), 3, (0,255,0), -1)
                        cv2.circle(frame, (int(ri_cx), int(ri_cy)), 3, (0,255,0), -1)
                else:
                    self.history_gaze.append(0.5)
                    gaze_status = "BLINK/MULTI"

                # LOGIKA ALERT HEAD (Pake Sudut Lama untuk text Alert)
                pitch, yaw, roll = calculate_head_pose_angles(face_landmarks, w, h)
                
                # Cek Threshold Sudut
                is_head_turned = (abs(yaw) > HEAD_YAW_THRESHOLD) or (abs(pitch) > HEAD_PITCH_THRESHOLD)
                head_status = "TURNED" if is_head_turned else "NORMAL"
                self.history_head_pose.append((pitch, yaw, roll))
            
            else:
                self.history_gaze.append(0.5)

            # Update History
            self.history_face_count.append(num_faces)
            self.history_eye_count.append(total_eyes)

            # Update Alert Buffers
            self.gaze_away_buffer.append(1 if is_gaze_away else 0)
            self.head_turned_buffer.append(1 if is_head_turned else 0)
            
            gaze_pct = sum(self.gaze_away_buffer)/len(self.gaze_away_buffer) if self.gaze_away_buffer else 0
            head_pct = sum(self.head_turned_buffer)/len(self.head_turned_buffer) if self.head_turned_buffer else 0
            
            if is_gaze_away: self.gaze_away_frames += 1
            if is_head_turned: self.head_turned_frames += 1

            # Render Display
            annotated_frame = r.plot()
            
            labels = []
            if is_multi_face: 
                labels.append(f"Multi Face ({num_faces})")
                cv2.putText(annotated_frame, f"ALERT: {num_faces} FACES", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            if is_multi_eye: 
                labels.append(f"Multi Eye ({total_eyes})")
                cv2.putText(annotated_frame, f"ALERT: {total_eyes} EYES", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            if count_phone > 0: labels.append("Phone")
            if gaze_pct > 0.6: labels.append("Gaze Susp")
            if head_pct > 0.6: labels.append("Head Susp")
            
            if labels and self.cooldown_timer == 0:
                self.suspicious_frames_data.append((frame.copy(), ", ".join(labels), self.frame_count))
                self.cooldown_timer = 30
            if self.cooldown_timer > 0: self.cooldown_timer -= 1
            
            current_stats = {
                "frame": self.frame_count,
                "total_frames": total_frames,
                "person_count": num_faces,
                "phone_count": count_phone,
                "gaze_away_pct": gaze_pct,
                "head_turned_pct": head_pct
            }
            yield annotated_frame, current_stats
            
        cap.release()

    def get_analysis_stats(self):
        total_frames = max(1, self.frame_count)
        
        gaze_away_pct = (self.gaze_away_frames / total_frames) * 100
        head_turned_pct = (self.head_turned_frames / total_frames) * 100
        
        stats = {
            "total_frames": self.frame_count,
            "max_people": self.max_faces_detected,
            "phone_detected": self.total_phone_frames > 0,
            "phone_frames": self.total_phone_frames,
            "gaze_away_pct": round(gaze_away_pct, 1),
            "head_turned_pct": round(head_turned_pct, 1),
            "suspicious_count": len(self.suspicious_frames_data),
            "gaze_classification": self.gaze_heatmap.classify_report(mode="gaze"),
            "head_classification": self.head_heatmap.classify_report(mode="head"),
            "gaze_dominant_zone": self.gaze_heatmap.get_dominant_zone(),
            "head_dominant_zone": self.head_heatmap.get_dominant_zone(),
            "gaze_zone_data": self.gaze_heatmap.get_report(),
            "head_zone_data": self.head_heatmap.get_report()
        }
        return stats

    def generate_gaze_pose_figure(self):
        fig = plt.figure(figsize=(20, 12))
        
        # Cek panjang list
        if len(self.suspicious_frames_data) > 0:
            gs = GridSpec(nrows=3, ncols=4, figure=fig, hspace=0.4, wspace=0.3)
        else:
            gs = GridSpec(nrows=2, ncols=4, figure=fig, hspace=0.4, wspace=0.3)

        # GRAPH 1: Head Pose (Angle)
        ax_head = fig.add_subplot(gs[0, :2])
        if self.history_head_pose:
            head_data = np.array(self.history_head_pose)
            ax_head.plot(head_data[:, 0], color='orange', label='Pitch (Up/Down)', alpha=0.8)
            ax_head.plot(head_data[:, 1], color='blue', label='Yaw (Left/Right)', alpha=0.8)
        ax_head.set_title("Head Pose Angles (Degrees)")
        ax_head.legend()
        ax_head.grid(True, linestyle=':', alpha=0.6)

        # GRAPH 2: Gaze Ratio
        ax_gaze = fig.add_subplot(gs[0, 2:])
        ax_gaze.plot(self.history_gaze, color='green', label='Gaze Ratio')
        ax_gaze.axhline(0.5, linestyle='--', color='gray')
        ax_gaze.set_title("Gaze Ratio Tracking (0-1)")
        ax_gaze.set_ylim(0, 1)

        # HEATMAPS (Judul Dinamis)
        ax3 = fig.add_subplot(gs[1, 0:2])
        ax3.imshow(cv2.cvtColor(self.head_heatmap.get_visual(), cv2.COLOR_BGR2RGB))
        ax3.set_title(f"Head Pose Heatmap\n({self.head_heatmap.classify_report(mode='head')})", fontsize=11, color='darkblue') 
        ax3.axis('off')

        ax4 = fig.add_subplot(gs[1, 2:])
        ax4.imshow(cv2.cvtColor(self.gaze_heatmap.get_visual(), cv2.COLOR_BGR2RGB))
        ax4.set_title(f"Gaze Heatmap\n({self.gaze_heatmap.classify_report(mode='gaze')})", fontsize=11, color='darkgreen') 
        ax4.axis('off')

        # EVIDENCE
        if len(self.suspicious_frames_data) > 0:
            evidence_list = self.suspicious_frames_data[:4]
            for i in range(4):
                ax_ev = fig.add_subplot(gs[2, i])
                if i < len(evidence_list):
                    data = evidence_list[i]
                    img, label, f_idx = data[0], data[1], data[2]
                    ax_ev.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    ax_ev.set_title(f"Frame {f_idx}\n{label}", fontsize=9, color='red')
                ax_ev.axis('off')

        plt.tight_layout()
        return fig

    def generate_object_figure(self):
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
        import cv2

        fig = plt.figure(figsize=(20, 10))
        
        # Cek apakah ada bukti HP yang tertangkap
        has_phone_evidence = len(self.phone_evidence) > 0
        
        if has_phone_evidence:
            # Jika ada bukti HP: Buat 2 Baris (Baris 1: Grafik, Baris 2: Foto HP)
            gs = GridSpec(nrows=2, ncols=4, figure=fig, height_ratios=[2.5, 1], hspace=0.4)
            ax1 = fig.add_subplot(gs[0, :])
        else:
            # Jika tidak ada bukti HP: Cukup 1 Baris Full untuk Grafik
            gs = GridSpec(nrows=1, ncols=1, figure=fig)
            ax1 = fig.add_subplot(gs[0, 0])
        
        # --- PLOT GRAFIK ---
        ax1.plot(self.history_face_count, label='Face Count', color='#e74c3c', linewidth=2)
        ax1.plot(self.history_eye_count, label='Eye Count', color='#3498db', linewidth=2, linestyle='--')
        ax1.plot(self.history_phone, label='Phone Detected', color='#d62728', linewidth=2, linestyle=':')
        
        ax1.set_title("Integrity Timeline: Multi-Face, Eyes & Phone", fontsize=16, fontweight='bold', pad=15)
        ax1.set_ylabel("Count", fontsize=12)
        ax1.set_xlabel("Frame Sequence", fontsize=12)
        ax1.legend(loc='upper right', fontsize=12)
        ax1.grid(True, linestyle='--', alpha=0.6)
        ax1.axhline(1, color='green', linestyle='-', alpha=0.3, label='Safe Face Limit')
        
        max_y = max(max(self.history_face_count, default=1), max(self.history_eye_count, default=2))
        ax1.set_ylim(-0.1, max_y + 1.5)

        # --- PLOT BUKTI HP DI BARIS KE-2 ---
        if has_phone_evidence:
            for i in range(4):
                ax_ev = fig.add_subplot(gs[1, i])
                
                if i < len(self.phone_evidence):
                    # Ambil data bukti
                    data = self.phone_evidence[i]
                    img, label, f_idx = data[0], data[1], data[2]
                    
                    # Convert BGR to RGB & Resize dikit biar ringan
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    ax_ev.imshow(img_rgb)
                    ax_ev.set_title(f"Frame {f_idx}\n{label}", fontsize=9, color='red', fontweight='bold')
                    
                    # Beri border merah biar kelihatan alert
                    for spine in ax_ev.spines.values():
                        spine.set_edgecolor('red')
                        spine.set_linewidth(2)

                ax_ev.axis('off')

        plt.tight_layout()
        return fig