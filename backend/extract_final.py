import cv2
import mediapipe as mp
import numpy as np
import csv
import os

# ==========================================
# 📂 설정
# ==========================================
video_folder = "videos"      
csv_file = "squat_data.csv"  
AUGMENT_GOOD_DATA = True     

# 🔥 [NEW] 서 있는 장면은 버리고, 무릎이 이 각도보다 굽혀져야 저장함!
SQUAT_THRESHOLD_ANGLE = 160.0  # (180도=완전 펴짐, 160도 이하부터 저장)

# ==========================================
# 🧮 수학 함수들
# ==========================================
def angle_between(v1, v2):
    v1 = np.array(v1); v2 = np.array(v2)
    dot = np.dot(v1, v2)
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom == 0: return 0.0
    return np.degrees(np.arccos(np.clip(dot/denom, -1.0, 1.0)))

def get_shoulder_width(lm):
    return np.linalg.norm(np.array([lm[11].x, lm[11].y]) - np.array([lm[12].x, lm[12].y]))

# 1. 척추 & 고관절 각도
def compute_back_angles(lm):
    L_sh = lm[11]; R_sh = lm[12]
    L_hip = lm[23]; R_hip = lm[24]
    L_knee = lm[25]; R_knee = lm[26]

    shoulders_mid = np.array([(L_sh.x+R_sh.x)/2, (L_sh.y+R_sh.y)/2])
    hips_mid = np.array([(L_hip.x+R_hip.x)/2, (L_hip.y+R_hip.y)/2])
    knees_mid = np.array([(L_knee.x+R_knee.x)/2, (L_knee.y+R_knee.y)/2])

    trunk_angle = angle_between(shoulders_mid - hips_mid, np.array([0, -1]))
    hip_angle = angle_between(shoulders_mid - hips_mid, knees_mid - hips_mid)
    return trunk_angle, hip_angle

# 2. 무릎 쏠림 (비율)
def compute_knee_offset_ratio(lm, sh_width):
    l_ideal = (lm[23].x + lm[27].x) / 2
    r_ideal = (lm[24].x + lm[28].x) / 2
    l_off = (lm[25].x - l_ideal) / sh_width
    r_off = (lm[26].x - r_ideal) / sh_width
    return l_off, r_off

# 3. 골반 쏠림 (비율)
def compute_hip_shift_ratio(lm, sh_width):
    hip_x = (lm[23].x + lm[24].x) / 2
    foot_x = (lm[27].x + lm[28].x) / 2
    return (hip_x - foot_x) / sh_width

# 4. 발 너비 (비율)
def compute_foot_width_ratio(lm, sh_width):
    return abs(lm[27].x - lm[28].x) / sh_width, abs(lm[27].y - lm[28].y) / sh_width

# 🔥 [NEW] 지금 스쿼트 중인가? (무릎 각도로 판별)
def is_squatting(lm):
    # 왼쪽 무릎 각도 계산
    a = np.array([lm[23].x, lm[23].y]) # Hip
    b = np.array([lm[25].x, lm[25].y]) # Knee
    c = np.array([lm[27].x, lm[27].y]) # Ankle
    
    ba = a - b; bc = c - b
    angle = angle_between(ba, bc)
    
    # 무릎이 160도보다 작으면(굽혔으면) True, 펴져 있으면 False
    return angle < SQUAT_THRESHOLD_ANGLE

# 🔥 [NEW] 정면인가 측면인가? (어깨 Z값 차이 이용)
def get_view_feature(lm, sh_width):
    # 왼쪽 어깨 Z - 오른쪽 어깨 Z (절댓값)
    # 정면이면 0에 가깝고, 측면이면 값이 커짐
    z_diff = abs(lm[11].z - lm[12].z)
    # 이것도 어깨 너비로 나눠서 비율로 만듦 (정규화)
    return z_diff / sh_width

# ==========================================
# 🏷️ 유틸리티
# ==========================================
def get_label(filename):
    filename = filename.lower()
    if "rounding_back" in filename: return 3
    if "good" in filename:         return 0
    if "knee_in" in filename:      return 1
    if "hip_shift" in filename:    return 2
    if "heel_raise" in filename:   return 4
    if "knee_out" in filename:     return 5
    if "uneven_feet" in filename:  return 6
    if "narrow" in filename:       return 7
    if "shaking" in filename:      return 8
    return -1

mp_pose = mp.solutions.pose
def is_full_body_visible(landmarks):
    check_points = [0, 11, 12, 23, 24, 25, 26, 27, 28]
    for idx in check_points:
        if landmarks[idx].visibility < 0.5: return False
    return True

# ==========================================
# 🚀 메인 실행
# ==========================================
headers = ['label']
for i in range(33): headers += [f'x{i}', f'y{i}', f'z{i}', f'v{i}']
# 🔥 [NEW] view_angle_ratio 추가됨!
headers += ['trunk_angle', 'hip_angle', 'knee_l_ratio', 'knee_r_ratio', 'hip_shift_ratio', 'foot_width_ratio', 'foot_diff_ratio', 'view_angle_ratio']

with open(csv_file, mode='w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(headers)

if not os.path.exists(video_folder):
    print(f"❌ '{video_folder}' 폴더가 없어!")
    exit()

video_files = [f for f in os.listdir(video_folder) if f.endswith('.mp4')]
print(f"📂 {len(video_files)}개 영상 처리 시작... (서 있는 구간 자동 삭제 중 ✂️)\n")

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5, model_complexity=1) as pose:
    
    for idx, file_name in enumerate(video_files):
        label = get_label(file_name)
        if label == -1: continue

        cap = cv2.VideoCapture(os.path.join(video_folder, file_name))
        count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            process_queue = [(frame, "orig")]
            if label == 0 and AUGMENT_GOOD_DATA:
                process_queue.append((cv2.flip(frame, 1), "flip"))

            for img_input, tag in process_queue:
                image = cv2.cvtColor(img_input, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                results = pose.process(image)
                
                if results.pose_landmarks:
                    lm = results.pose_landmarks.landmark
                    
                    # 🔥 1. 전신이 다 나왔는가? AND 2. 스쿼트 동작 중인가?(서 있지 않은가?)
                    if is_full_body_visible(lm) and is_squatting(lm):
                        
                        # 좌표 & 기준값
                        pose_row = list(np.array([[l.x, l.y, l.z, l.visibility] for l in lm]).flatten())
                        sh_width = get_shoulder_width(lm)
                        
                        # 특징 추출
                        trunk, hip = compute_back_angles(lm)
                        k_l, k_r = compute_knee_offset_ratio(lm, sh_width)
                        h_shift = compute_hip_shift_ratio(lm, sh_width)
                        f_width, f_diff = compute_foot_width_ratio(lm, sh_width)
                        view_feat = get_view_feature(lm, sh_width) # 정면/측면 정보

                        # 저장
                        full_data = [label] + pose_row + [trunk, hip, k_l, k_r, h_shift, f_width, f_diff, view_feat]
                        
                        with open(csv_file, mode='a', newline='') as f:
                            writer = csv.writer(f)
                            writer.writerow(full_data)
                        count += 1
                        
        cap.release()
        print(f"[{idx+1}/{len(video_files)}] {file_name} -> {count}개 프레임 저장 (Label {label})")

print(f"\n🎉 최종 완료! 서 있는 장면은 싹 걸러내고, 진짜 운동 데이터만 남겼어! 🍯")