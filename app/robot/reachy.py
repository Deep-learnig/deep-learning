"""실제 Reachy Mini 몸짓. 각도와 방향(부호)은 시뮬레이터/실물에서 확인 후 조정."""
from reachy_mini.utils import create_head_pose

from app.interfaces import Intent

# (roll, pitch) 도 단위 자세의 순서
MOTIONS = {
    Intent.QUESTION: [(20, 0)],                            # 갸우뚱
    Intent.INFO: [(0, 15), (0, -5), (0, 15)],              # 끄덕임
    Intent.APOLOGY: [(0, 25), (0, 25)],                    # 숙이고 잠시 유지
}


class ReachyRobot:
    def __init__(self, mini):
        self.mini = mini

    def _move(self, roll: float, pitch: float) -> None:
        pose = create_head_pose(roll=roll, pitch=pitch, degrees=True)
        self.mini.goto_target(head=pose, duration=0.4)

    def gesture(self, intent: Intent) -> None:
        for roll, pitch in MOTIONS[intent]:
            self._move(roll, pitch)
        self._move(0, 0)
