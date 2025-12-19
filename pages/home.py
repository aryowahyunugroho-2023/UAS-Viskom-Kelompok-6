import os
import tempfile
import cv2
import streamlit as st
import numpy as np
from analyzer import InterviewAnalyzer

# --------- Pengaturan Halaman ---------
st.set_page_config(layout="wide", page_title="aView - AI Interview Analyzer")

# --------- Inisialisasi Session State ---------
if 'video_analysis_result' not in st.session_state:
    st.session_state['video_analysis_result'] = None

if 'behavioral_summary' not in st.session_state:
    st.session_state['behavioral_summary'] = None

if 'fig_gaze_pose' not in st.session_state:
    st.session_state['fig_gaze_pose'] = None

if 'fig_object' not in st.session_state:
    st.session_state['fig_object'] = None

# --------- Load Analyzer (Cached) ---------
@st.cache_resource
def load_analyzer():
    return InterviewAnalyzer(model_path="mobile_phone.pt")

analyzer_instance = load_analyzer()

# ----------------------------------------------
# UI HEADER
# ----------------------------------------------
col_aView, col_desc = st.columns([0.4, 0.6], gap="small")

with col_aView:
    st.markdown(
        """
        <div style="text-align: center; margin-top: 10px;">
            <h1 style="font-size: 7rem; line-height: 1; margin: 0; padding: 0;">
                <span style="color: #000000;">a</span>
                <span style="background: linear-gradient(90deg, #4A90E2, #7B61FF); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                    View
                </span>
            </h1>
        </div>
        """,
        unsafe_allow_html=True
    )

with col_desc:
    st.markdown(
        """
        <div style="display: flex; flex-direction: column; justify-content: center; height: 100%; padding-top: 5px;">
            <h3 style="margin-top: 0; margin-bottom: 2px;">
                Automated <span style="color: blue;">AI</span>nterview Analyzer
            </h3>
            <p style="font-size: 1rem; color: #555; margin-top: 0;">
                Welcome to <strong>aView</strong> - your go-to platform for effortless interview cheating detection analysis.
                Simply upload your interview video, and let our AI-powered system analyze the content for you.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

st.divider()

# ----------------------------------------------
# UPLOAD & ACTION SECTION
# ----------------------------------------------
m_col1, m_col2 = st.columns([0.5, 0.5], gap="medium")

with m_col1:
    uploaded_file = st.file_uploader(
        "#### Upload Your Interview Video",
        type=["mp4", "mov", "avi", "mkv", "webm"]
    )

    if uploaded_file is None:
        st.markdown(
            """
            <div style="width: 100%; height: 300px; border: 2px dashed #cccccc; border-radius: 10px; display: flex; justify-content: center; align-items: center; color: #777; font-size: 1.1rem;">
                No video uploaded yet.
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.video(uploaded_file)

with m_col2:
    st.write("#### Live Analysis Preview")
    frame_placeholder = st.empty()
    stats_placeholder = st.empty()
    progress_bar = st.progress(0)
    
    analyse_now = st.button("Analyze Now", type="primary", use_container_width=True, disabled=(uploaded_file is None))

# ----------------------------------------------
# LOGIC PEMROSESAN (CORE)
# ----------------------------------------------
if analyse_now and uploaded_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False) 
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    st.toast("Starting analysis...", icon="🚀")
    
    # --- 1. Loop Processing (Generator) ---
    for processed_frame, live_stats in analyzer_instance.process_video(video_path):
        frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

        curr_frame = live_stats['frame'] 
        tot_frame = live_stats['total_frames']

        if tot_frame > 0:
            progress_val = min(curr_frame / tot_frame, 1.0)
            progress_bar.progress(progress_val)
        
        stats_placeholder.markdown(f"""
        <div style="display:flex; flex-direction: column; gap: 5px;">
            <div style="background-color:#e8f0fe; padding:8px; border-radius:5px; text-align:center; font-weight:bold; color:#1557b0; border: 1px solid #b3d7ff;">
                🎬 Frame Processed: {curr_frame} / {tot_frame}
            </div>
            <div style="display:flex; justify-content: space-between; background-color:#f0f2f6; padding:10px; border-radius:5px;">
                <div>👥 Faces: <strong>{live_stats['person_count']}</strong></div>
                <div>📱 Phone: <strong>{'YES' if live_stats['phone_count'] > 0 else 'NO'}</strong></div>
                <div>👀 Gaze Susp: <strong>{live_stats['gaze_away_pct']*100:.0f}%</strong></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    progress_bar.progress(100)
    
    # --- Post Processing: Generate Reports & Figures ---
    stats = analyzer_instance.get_analysis_stats()           # Data angka
    fig_gaze = analyzer_instance.generate_gaze_pose_figure() # Grafik Gaze & Heatmap
    fig_object = analyzer_instance.generate_object_figure()  # Grafik Object

    # --- Prepare Behavioral Summary Data ---
    risk_factors = []
    insights = []
    
    # Gunakan 'stats' dictionary untuk logic
    if stats['max_people'] > 1:
        insights.append("⚠️ Multiple faces detected (Potential assistance).")
        risk_factors.append("Multiple Faces")
    
    if stats['phone_detected']:
        insights.append("⚠️ Phone detected during interview.")
        risk_factors.append("Phone Usage")
        
    # Ambil data heatmap langsung dari instance
    gaze_center_pct = stats['gaze_zone_data'].get("Center", 0)
    head_center_pct = stats['head_zone_data'].get("Center", 0)

    if gaze_center_pct < 50:
        insights.append(f"⚠️ Poor eye contact consistency.")
        risk_factors.append("Poor Gaze")
        risk_factors.append("Poor Gaze")
    elif gaze_center_pct < 70:
        insights.append(f"⚠️ Inconsistent eye contact.")
        risk_factors.append("Poor Gaze")
    elif gaze_center_pct < 85:
        insights.append(f"✅ Good eye contact maintained ({gaze_center_pct:.1f}% center focus).")
    else:
        insights.append(f"✅ Excellent eye contact maintained ({gaze_center_pct:.1f}% center focus).")
        
    if head_center_pct < 50:
        insights.append("⚠️ Distracted head pose detected.")
        risk_factors.append("Distracted Head Pose")
        risk_factors.append("Distracted Head Pose")
    elif head_center_pct < 70:
        insights.append("⚠️ Frequent head turning detected.")
        risk_factors.append("Distracted Head Pose")
    elif head_center_pct < 85:
        insights.append(f"✅ Stable head pose maintained ({head_center_pct:.1f}% center focus).")
    else:
        insights.append(f"✅ Excellent head pose maintained ({head_center_pct:.1f}% center focus).")
    
    if len(risk_factors) < 2:
        risk_level = "Low"
    elif len(risk_factors) < 3:
        risk_level = "Medium"
    elif len(risk_factors) < 4:
        risk_level = "Medium-High"
    else:
        risk_level = "High"

    # risk_level = "High" if len(risk_factors) >= 2 else ("Medium" if len(risk_factors) == 1 else "Low")

    # --- Simpan ke Session State ---
    st.session_state['behavioral_summary'] = {
        'risk_level': risk_level,
        'behavioral_insights': insights
    }

    # Convert Heatmap Images BGR to RGB for UI Display (Detailed View)
    gaze_img_rgb = cv2.cvtColor(analyzer_instance.gaze_heatmap.get_visual(), cv2.COLOR_BGR2RGB)
    head_img_rgb = cv2.cvtColor(analyzer_instance.head_heatmap.get_visual(), cv2.COLOR_BGR2RGB)

    st.session_state['video_analysis_result'] = {
        'head_analysis': {
            'classification': stats['head_classification'],
            'dominant_zone': stats['head_dominant_zone'],
            'heatmap_image': head_img_rgb,
            'percentage_report': stats['head_zone_data']
        },
        'gaze_analysis': {
            'classification': stats['gaze_classification'],
            'dominant_zone': stats['gaze_dominant_zone'],
            'heatmap_image': gaze_img_rgb,
            'percentage_report': stats['gaze_zone_data']
        }
    }
    
    # Simpan Figure Matplotlib
    st.session_state['fig_gaze_pose'] = fig_gaze
    st.session_state['fig_object'] = fig_object
    st.session_state['analysis_stats'] = stats

    st.success("Analysis Complete! Check the results below.")
    st.rerun()

# ----------------------------------------------
# RESULTS SECTION UI
# ----------------------------------------------
st.divider()
st.markdown("### Analysis Results")

resultTab1, resultTab2 = st.tabs(["Gaze & Pose Estimation", "Object & Integrity Graph"])

# --- GAZE & POSE ---
with resultTab1:
    vid_res = st.session_state.get('video_analysis_result', None)
    vid_sum = st.session_state.get('behavioral_summary', None)
    fig_gaze = st.session_state.get('fig_gaze_pose', None)
    stats = st.session_state.get('analysis_stats', {}) # Ambil raw stats untuk angka detail

    if vid_res is None:
        st.info("No video analysis data available yet. Please upload a video and click 'Analyze Now'.")
    else:
        # --- ENHANCED SUMMARY CARDS ---
        head_center = vid_res['head_analysis']['percentage_report'].get('Center', 0)
        gaze_center = vid_res['gaze_analysis']['percentage_report'].get('Center', 0)
        
        col_sum1, col_sum2 = st.columns(2)
        
        with col_sum1:
            st.markdown(f"""
            <div style="padding:15px; background-color:#f8f9fa; border-radius:8px; border-left: 5px solid #4A90E2; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <small style="color: #4A90E2; font-weight:bold;">HEAD STABILITY</small>
                    <small style="background:#e8f0fe; color:#1557b0; padding:2px 8px; border-radius:10px;">{head_center}% Focus</small>
                </div>
                <span style="font-size: 1.2rem; font-weight: bold; color: #333;">{vid_res['head_analysis']['classification']}</span><br>
                <span style="font-size: 0.9rem; color: #666;">Dominant Zone: <strong>{vid_res['head_analysis']['dominant_zone']}</strong></span>
            </div>
            """, unsafe_allow_html=True)

        with col_sum2:
            st.markdown(f"""
            <div style="padding:15px; background-color:#f8f9fa; border-radius:8px; border-left: 5px solid #7B61FF; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
                 <div style="display:flex; justify-content:space-between; align-items:center;">
                    <small style="color: #7B61FF; font-weight:bold;">EYE CONTACT</small>
                    <small style="background:#f3e8fd; color:#5b21b6; padding:2px 8px; border-radius:10px;">{gaze_center}% Focus</small>
                </div>
                <span style="font-size: 1.2rem; font-weight: bold; color: #333;">{vid_res['gaze_analysis']['classification']}</span><br>
                <span style="font-size: 0.9rem; color: #666;">Dominant Zone: <strong>{vid_res['gaze_analysis']['dominant_zone']}</strong></span>
            </div>
            """, unsafe_allow_html=True)

        st.write("") # Spacer

        # BEHAVIORAL INSIGHTS (RISK & ANALYSIS) ---
        if vid_sum:
            risk = vid_sum.get('risk_level', 'Unknown')
            insights_list = vid_sum.get('behavioral_insights', [])
            
            risk_colors = {
                "Low": "#28a745",         # Hijau
                "Medium": "#ffc107",      # Kuning (Warning)
                "Medium-High": "#fd7e14", # Oren
                "High": "#dc3545"         # Merah
            }
            risk_color = risk_colors.get(risk, "#dc3545")

            # risk_color = "#28a745" if risk == "Low" else ("#fd7e14" if risk == "Medium" else "#dc3545")
            list_html = "".join([f"<li style='margin-bottom:5px;'>{item}</li>" for item in insights_list])
            
            st.markdown(f"""
            <div style="padding:15px; background-color:#eef6fc; border-radius:10px; border:1px solid #d1e7dd; margin-bottom: 20px;">
                <div style="margin-bottom:10px; display:flex; align-items:center; gap:10px;">
                    <strong>🔍 Behavioral Analysis:</strong> 
                    <span style="background-color:{risk_color}; color:white; padding:2px 8px; border-radius:4px; font-size:0.9rem;">Risk: {risk}</span>
                </div>
                <ul style="margin:0; padding-left:20px; color:#444;">
                    {list_html}
                </ul>
            </div>
            """, unsafe_allow_html=True)

        st.space("small")

        # DETAILED ZONE BREAKDOWN (VISUAL BARS)
        st.markdown("#### Directional Breakdown")
        st.caption("Detailed distribution of where the candidate was looking/facing throughout the session.")
        
        col_zone_head, col_zone_gaze = st.columns(2)
        
        # Helper function untuk menampilkan progress bar zona
        def render_zone_bars(report_data, title, color_theme):
            # Kelompokkan data
            center = report_data.get('Center', 0)
            
            # Horizontal (Total semua sisi kiri/kanan)
            left = sum([v for k, v in report_data.items() if 'Left' in k])
            right = sum([v for k, v in report_data.items() if 'Right' in k])
            
            # Vertical
            up_center = report_data.get('Top-Center', 0)
            down_center = report_data.get('Bottom-Center', 0)

            st.markdown(f"**{title}**")
            
            # Center Focus Bar (Utama)
            st.write(f"Center Focus ({center}%)")
            st.progress(int(center)/100, text=None)
            
            # Directional Metrics (Style seragam 4 kolom)
            # Layout: Kiri | Atas(C) | Bawah(C) | Kanan
            c_left, c_up, c_down, c_right = st.columns(4)
            
            with c_left:
                st.metric("Left Bias", f"{left:.1f}%", delta_color="off")
            
            with c_up:
                st.metric("Top-C Bias", f"{up_center:.1f}%", delta_color="off")
                
            with c_down:
                st.metric("Btm-C Bias", f"{down_center:.1f}%", delta_color="off")
                
            with c_right:
                st.metric("Right Bias", f"{right:.1f}%", delta_color="off")
                
            # Warning Khusus untuk Downward Gaze (Reading indicator)
            # down_center sebagai indikator paling kuat untuk membaca notes
            if down_center > 25:
                st.warning(f"⚠️ High Downward Center Gaze: {down_center:.1f}% (Potential Reading)")
        
        with col_zone_gaze:
            st.success("👁️ Eye Gaze Direction")
            render_zone_bars(vid_res['gaze_analysis']['percentage_report'], "Focus Metrics", "purple")
            
            with st.expander("See Raw Gaze Data (%)"):
                 st.dataframe(vid_res['gaze_analysis']['percentage_report'], use_container_width=True)

        with col_zone_head:
            st.info("👤 Head Orientation")
            render_zone_bars(vid_res['head_analysis']['percentage_report'], "Stability Metrics", "blue")
            
            with st.expander("See Raw Head Data (%)"):
                st.dataframe(vid_res['head_analysis']['percentage_report'], use_container_width=True)

        st.divider()

        # COMPREHENSIVE DASHBOARD (CHART)
        if fig_gaze:
             st.markdown("#### Temporal Timeline & Evidence")
             st.caption("Visual evidence of behavior over time. Spikes indicate movement/deviation.")
             st.pyplot(fig_gaze)

# --- TAB 2: OBJECT DETECTION ---
with resultTab2:
    st.markdown("### Object Detection & Integrity Timeline")
    
    fig_obj = st.session_state.get('fig_object', None)
    stats = st.session_state.get('analysis_stats', None) # Ambil data angka
    
    if fig_obj and stats:
        # Tampilkan Key Metrics
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        
        with col_m1:
            st.metric("Max Faces Detected", stats['max_people'], 
                      help="Jumlah wajah terbanyak yang muncul bersamaan dalam satu frame")
        
        with col_m2:
            phone_status = "YES" if stats['phone_detected'] else "NO"
            st.metric("Phone Detected", phone_status, 
                      delta="-Alert" if stats['phone_detected'] else "Safe", 
                      delta_color="normal" if stats['phone_detected'] else "normal")
            
        with col_m3:
            st.metric("Suspicious Frames", stats['suspicious_count'],
                      delta="-High" if stats['suspicious_count'] > 1 else "Low",
                      delta_color="normal" if stats['suspicious_count'] > 1 else "normal")

        with col_m4:
            # Hitung total durasi frames / fps (asumsi 30fps untuk estimasi kasar)
            est_duration = f"{stats['total_frames']/30:.1f}s"
            st.metric("Total Duration", est_duration)

        st.divider()

        # Tampilkan Integrity Audit
        col_text, col_graph = st.columns([0.35, 0.65])
        
        with col_text:
            st.markdown("#### 🛡️ Integrity Audit Log")
            st.caption("Summary based on the object detection result:")
            
            # Logic untuk Insight Text
            audit_logs = []
            
            # Cek Wajah
            if stats['max_people'] > 1:
                audit_logs.append(f"❌ Critical: Detected **{stats['max_people']} faces** simultaneously. Potential assistance detected.")
            elif stats['max_people'] == 0:
                audit_logs.append("⚠️ Warning: No face detected. Participant might be out of frame.")
            else:
                audit_logs.append("✅ Face Check: Single participant verified throughout the session.")

            # Cek HP
            if stats['phone_detected']:
                audit_logs.append(f"❌ Violation: Prohibited device (Phone) detected in **{stats['phone_frames']} frames**.")
            else:
                audit_logs.append("✅ Device Check: No phone or prohibited devices detected.")
            
            # Cek Suspicious Count
            if stats['suspicious_count'] > 0:
                audit_logs.append(f"⚠️ Alert: Captured **{stats['suspicious_count']}** frames with suspicious behavior.")
            else:
                audit_logs.append("✅ Behavior: No suspicious anomalies recorded.")

            # Render Logs
            for log in audit_logs:
                st.markdown(f"""
                <div style="background-color: #f9f9f9; padding: 10px; border-radius: 5px; margin-bottom: 8px; border-left: 3px solid #ccc;">
                    {log}
                </div>
                """, unsafe_allow_html=True)

        # Tampilkan Grafik Timeline
        with col_graph:
            st.pyplot(fig_obj)
            
    else:
        st.info("No integrity graph data available. Please analyze a video first.")