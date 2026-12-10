"""실제 Reachy Mini 몸짓. 각도와 방향(부호)은 시뮬레이터/실물에서 확인 후 조정.

각 단계: (roll, pitch, 안테나(오른, 왼) 도 단위 또는 None)
안테나가 안 움직이면 ANTENNAS_ENABLED = False 로 끄면 고개 동작만 한다.
"""
import numpy as np
from reachy_mini.utils import create_head_pose

from app.interfaces import Intent

ANTENNAS_ENABLED = True
STEP_SEC = 0.4

MOTIONS = {
    Intent.QUESTION: [(20, 0, (40, -40))],                                  # 갸우뚱 + 안테나 벌림
    Intent.INFO: [(0, 15, (0, 0)), (0, -5, (0, 0)), (0, 15, (0, 0))],       # 끄덕임
    Intent.APOLOGY: [(0, 25, (-30, 30)), (0, 25, (-30, 30))],               # 숙이고 안테나 내림
}


class ReachyRobot:
    def __init__(self, mini):
        self.mini = mini
        self.antennas = ANTENNAS_ENABLED

    def _move(self, roll: float, pitch: float, antennas=None) -> None:
        pose = create_head_pose(roll=roll, pitch=pitch, degrees=True)
        if self.antennas and antennas is not None:
            try:
                self.mini.goto_target(head=pose, antennas=np.deg2rad(antennas),
                                      duration=STEP_SEC)
                return
            except TypeError:
                self.antennas = False  # 이 SDK 버전은 antennas 인자 없음 -> 고개만
        self.mini.goto_target(head=pose, duration=STEP_SEC)

    def gesture(self, intent: Intent) -> None:
        try:
            for roll, pitch, ant in MOTIONS[intent]:
                self._move(roll, pitch, ant)
            self._move(0, 0, (0, 0))
        except Exception as e:  # noqa: BLE001  로봇 오류로 시연이 멈추지 않게
            print(f"  [로봇 오류] {e!r}")
