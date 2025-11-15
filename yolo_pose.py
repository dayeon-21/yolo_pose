import numpy as np
import math
from ultralytics import YOLO

def calculate_angle(a, b, c):
    """
    세 점 (a, b, c)에서 b를 꼭짓점으로 하는 관절 각도를 계산합니다.
    a, b, c는 [x, y] 형태의 Numpy 배열이어야 합니다.
    """
    # 벡터 BA와 BC 생성
    ba = a - b
    bc = c - b

    # 내적 및 크기 계산
    dot_product = np.dot(ba, bc)
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    # 코사인 법칙을 이용한 각도 계산
    if norm_ba == 0 or norm_bc == 0:
        return 0.0 # 관절이 겹치면 0도 반환 (오류 방지)

    cosine_angle = dot_product / (norm_ba * norm_bc)
    
    # cos 값은 -1과 1 사이로 제한해야 math.acos 오류를 방지할 수 있습니다.
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0) 
    
    # 라디안 -> 도로 변환하여 반환
    angle = np.degrees(np.arccos(cosine_angle))
    
    return angle


def classify_pose(keypoints, confidence_threshold=0.5):
    """
    YOLO-Pose 키포인트 데이터를 사용하여 자세를 분류합니다.

    Args:
        keypoints (dict 또는 list/array): 17개 관절의 [x, y] 좌표.
                                          (예: keypoints[13] = [x_lknee, y_lknee])
        confidence_threshold (float): 관절 신뢰도 임계값 (현재는 사용하지 않지만 확장을 위해 포함)

    Returns:
        str: 분류된 자세 ('Standing', 'Sitting', 'Lying', 'Other')
    """
    # COCO 키포인트 인덱스 (사용할 관절)
    L_HIP, R_HIP = 11, 12
    L_KNEE, R_KNEE = 13, 14
    L_ANKLE, R_ANKLE = 15, 16
    L_SHOULDER, R_SHOULDER = 5, 6
    
    # ------------------------- 1. 각도 계산 (무릎, 고관절) -------------------------
    
    # 관절 좌표 추출 (평균 사용 또는 신뢰도 높은 쪽 사용)
    # 여기서는 왼쪽 다리 기준으로 예시를 들고, 실제 구현 시 양쪽 다리 평균 또는 AND 조건 사용 권장
    
    try:
        # 왼쪽 무릎 각도 (LHip - LKnee - LAnkle)
        l_knee_angle = calculate_angle(keypoints[L_HIP], keypoints[L_KNEE], keypoints[L_ANKLE])
        
        # 왼쪽 고관절 각도 (LShoulder - LHip - LKnee)
        l_hip_angle = calculate_angle(keypoints[L_SHOULDER], keypoints[L_HIP], keypoints[L_KNEE])
    
    except IndexError:
        return "Other" # 키포인트 데이터 부족/오류

    # ------------------------- 2. 눕기 판별 (상체 수평성) -------------------------
    
    # 어깨 중심과 고관절 중심 좌표 계산
    shoulder_center = (keypoints[L_SHOULDER] + keypoints[R_SHOULDER]) / 2
    hip_center = (keypoints[L_HIP] + keypoints[R_HIP]) / 2
    
    # 상체(Torso)의 Y 좌표 차이 (수직/수평 판단의 근거)
    y_diff = abs(shoulder_center[1] - hip_center[1])
    
    # 대략적인 사람의 키(어깨-고관절 거리)
    torso_length = np.linalg.norm(shoulder_center - hip_center)
    
    # [규칙 1] 눕기 (Lying): Y 차이가 torso 길이의 15% 미만이면 수평으로 간주
    # (이미지 평면상에서 Y축이 위아래를 나타낸다고 가정)
    if y_diff < (torso_length * 0.15):
        return "Lying"

    # ------------------------- 3. 서기/앉기 판별 -------------------------
    
    # [규칙 2] 서기 (Standing)
    elif l_knee_angle > 165.0 and l_hip_angle > 160.0:
        return "Standing"
        
    # [규칙 3] 앉기 (Sitting)
    elif l_knee_angle < 135.0 and l_hip_angle < 140.0:
        return "Sitting"

    # ------------------------- 4. 기타 자세 -------------------------
    else:
        return "Other"

# 실제 YOLO-Pose 출력을 이 형식으로 변환해야 합니다.
# 예시: 17개 관절의 [x, y] 좌표 (Numpy 배열이라고 가정)
# [0:[x,y], 1:[x,y], ..., 16:[x,y]]
sample_keypoints_standing = np.array([
    # ... dummy data ...
    [300, 300], [300, 300], # 5, 6 (Shoulders)
    # ...
    [300, 500], [300, 500], # 11, 12 (Hips)
    [300, 700], [300, 700], # 13, 14 (Knees) - 거의 펴짐 (180도에 가까움)
    [300, 900], [300, 900]  # 15, 16 (Ankles)
])

def get_keypoints_from_yolo_output(model, image_path):
    """
    YOLOv8-pose 모델을 실행하고, 가장 신뢰도 높은 사람의 키포인트만 추출합니다.
    """
    # 1. 모델 예측 실행
    results = model(image_path) 
    
    # 2. 결과 처리 (첫 번째 이미지/결과만 사용)
    if not results or not results[0].keypoints.xyn.numel():
        print("키포인트를 찾을 수 없습니다.")
        return None
        
    # 3. 키포인트 데이터 추출
    # keypoints.data[0]는 첫 번째 감지된 사람의 키포인트 데이터입니다.
    # shape은 (17, 3) (x, y, confidence) 입니다.
    keypoints_xy = results[0].keypoints.data[0][:, :2].cpu().numpy() # [x, y] 좌표만 추출
    
    # 4. 키포인트가 17개인지 확인
    if keypoints_xy.shape[0] == 17:
        return keypoints_xy
    else:
        return None

# 실제 데이터로 테스트
# (위 sample_keypoints_standing은 가상 데이터이므로 실제 각도 계산을 해봐야 합니다.)
# pose = classify_pose(sample_keypoints_standing) 
# print(f"분류된 자세: {pose}")

if __name__ == "__main__":
    
    # ❗ 처리할 이미지 파일 리스트를 만듭니다 ❗
    image_files_to_process = [
        r"C:\Users\amy\yolopose\standing_phone.png",
        r"C:\Users\amy\yolopose\sitting_eating.png",
        r"C:\Users\amy\yolopose\sitting_eating2.png"
    ]
    
    # 1. 모델 로드 (반복문 밖에서 한 번만 로드)
    try:
        print("YOLO-Pose 모델 로딩 중...")
        model = YOLO('yolov8n-pose.pt') 
        print("✅ 모델 로드 완료.\n")
    except Exception as e:
        print(f"❌ YOLO 모델 로드 실패: {e}")
        exit()
        
    # 2. 리스트의 모든 파일에 대해 반복 실행
    for image_file in image_files_to_process:
        print(f"--- 이미지 분석 시작: **{image_file}** ---")
        
        # 3. YOLO 실행 및 키포인트 획득
        keypoints_data = get_keypoints_from_yolo_output(model, image_file)
        
        # 4. 자세 분류 함수 실행
        if keypoints_data is not None:
            pose_label = classify_pose(keypoints_data)
            print(f"✅ 최종 분류 결과: **{pose_label}**\n")
        else:
            print("❌ 오류: 유효한 키포인트를 추출하지 못했거나 사람이 감지되지 않았습니다.\n")