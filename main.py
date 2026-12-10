import argparse
import json
from pathlib import Path

from app.language.dummy import DummyLanguage
from app.pipeline import Pipeline
from app.sign.dummy import DummySign
from app.speech.dummy import DummySpeech
from app.ui.console import ConsoleScreen


def build_sign(kind: str, scenario: dict):
    if kind == "dummy":
        return DummySign(scenario)
    from app.sign.safe import SafeSign
    try:
        from app.sign.webcam import WebcamSign
        return SafeSign(WebcamSign(), scenario)  # 실패하면 더미로 자동 전환
    except Exception as e:  # noqa: BLE001  import/초기화 실패(모델 없음 등)
        print(f"[연동] WebcamSign 사용 불가 -> 더미: {e!r}")
        return DummySign(scenario)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sign", choices=["dummy", "webcam"], default="dummy")
    parser.add_argument("--robot", nargs="?", const="reachy", default="dummy",
                        choices=["dummy", "reachy"], help="--robot 만 쓰면 reachy")
    parser.add_argument("--ui", choices=["console", "window"], default="console")
    args = parser.parse_args()

    path = Path(__file__).parent / "data" / "scenario.json"
    scenario = json.loads(path.read_text(encoding="utf-8"))

    def run(robot):
        screen = ConsoleScreen()
        if args.ui == "window":
            from app.ui.window import WindowScreen
            screen = WindowScreen()
        pipeline = Pipeline(build_sign(args.sign, scenario), DummyLanguage(),
                            DummySpeech(scenario), robot, screen)
        if args.ui == "window":
            screen.run_with(pipeline.run)
        else:
            pipeline.run()

    if args.robot == "reachy":
        from reachy_mini import ReachyMini
        from app.robot.reachy import ReachyRobot
        with ReachyMini() as mini:
            run(ReachyRobot(mini))
    else:
        from app.robot.dummy import DummyRobot
        run(DummyRobot())


if __name__ == "__main__":
    main()
