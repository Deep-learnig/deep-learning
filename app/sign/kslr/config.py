"""수어 모듈 설정값. 학습(Colab)과 실시간이 같은 값을 써야 한다."""
import os
from pathlib import Path

# 경로: 이 모듈 폴더 기준이라 reachy-mini/sign 이든 app/sign/kslr 이든 그대로 동작
KSLR = Path(__file__).resolve().parent
_legacy = KSLR.parent / "data" / "npy"  # 처음 만든 곳(reachy-mini/data) 호환
DATA_DIR = Path(os.environ.get("SIGN_DATA_DIR") or (KSLR.parent / "data" if _legacy.is_dir() else KSLR / "data"))


def find_env():
    """가장 가까운 상위 폴더의 .env (API 키). 없으면 None"""
    for d in [KSLR, *KSLR.parents][:5]:
        if (d / ".env").exists():
            return d / ".env"
    return None


def load_env():
    f = find_env()
    if f:
        for line in f.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


VOCAB = ["머리", "배", "목", "허리", "아프다", "오늘", "어제", "일주일",
         "열", "기침", "콧물", "네", "아니요", "감사합니다",
         "기다리다"]  # 팀 시나리오(app 쪽 data/scenario.json) 단어. state 없이 부를 때(ALL)만 인식

STATE_VOCAB = {
    "SYMPTOM": ["머리", "배", "목", "허리", "아프다"],
    "WHEN": ["오늘", "어제", "일주일"],
    "EXTRA_YN": ["네", "아니요"],
    "EXTRA": ["열", "기침", "콧물", "머리", "배", "목", "허리", "아프다"],
    "CONFIRM": ["네", "아니요"],
    "END": ["감사합니다"],
}

# 우리 단어 -> AI Hub 라벨 (Phase 1 결과). 비어 있으면 직접 촬영만.
# 대체 (AI Hub에 그 단어가 없음, 팀 확인 필요): 네<-맞다, 아니요<-아니다, 어제<-어제밤, 열<-체온
AIHUB_ALIAS = {
    "머리": ["머리"], "배": ["배"], "목": ["목"], "아프다": ["아프다"],
    "오늘": ["오늘"], "콧물": ["콧물"], "감사합니다": ["감사합니다"],
    "네": ["맞다"], "아니요": ["아니다"], "기다리다": ["기다리다"],
    "어제": ["어제밤"], "열": ["체온"],
}
MAX_CLIPS_PER_WORD = 80  # 맞다처럼 구간이 수천 개인 단어 제한

# 키포인트
SEQ_LEN = 30
POSE_IDX = [0, 11, 12, 13, 14, 15, 16]  # 코, 어깨, 팔꿈치, 손목 (좌우)
N_POINTS = 21 + 21 + len(POSE_IDX)       # 왼손, 오른손, 포즈
FEAT_DIM = N_POINTS * 2                  # x, y
MIN_HAND_RATIO = 0.5  # 손이 잡힌 프레임 비율이 이보다 낮은 영상은 제외
CLIP_MARGIN_SEC = 0.2  # 라벨 구간 앞뒤 여유

HOLISTIC_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
                      "holistic_landmarker/float16/latest/holistic_landmarker.task")

# 학습
# 좌우 반전해도 뜻이 같은 단어만 반전 증강. 어떤 단어가 괜찮은지 팀 확인 전이라 비워 둠.
MIRROR_SAFE: list[str] = []
VAL_RATIO = 0.2  # 촬영자 기준으로 이 비율만큼 검증용

# 실시간
CONF_THRESHOLD = 0.6
HAND_DOWN_Y = 1.6       # 정규화 좌표에서 손목 y가 이보다 크면(어깨 아래 1.6 어깨너비) 손 내림
STILL_SPEED = 0.03      # 프레임당 손목 이동이 이보다 작으면 멈춤 (어깨너비 단위)
WORD_PAUSE_SEC = 0.5    # 이만큼 멈추거나 손 내리면 단어 끝
SENTENCE_END_SEC = 2.0  # 이만큼 손 내리고 있으면 문장 끝
MIN_WORD_FRAMES = 8     # 이보다 짧은 구간은 무시 (손 잠깐 흔들림)

# 문장 변환 (Phase 5). 키는 .env 에서 읽음: ANTHROPIC_API_KEY / OPENAI_API_KEY
LLM_PROVIDER = "anthropic"  # anthropic | openai | none
LLM_MODEL = {"anthropic": "claude-opus-5-5", "openai": "gpt-4o-mini"}

# recognize() 를 웹캠 없이 테스트: 환경변수 SIGN_MOCK=1 이면 mock/ 의 샘플 JSON 반환
CAMERA_INDEX = 0

# 팀 인터페이스(recognize_words)는 state를 안 넘기므로 전체 어휘로 인식
STATE_VOCAB["ALL"] = list(VOCAB)
