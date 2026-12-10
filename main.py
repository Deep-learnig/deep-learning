import argparse
import json
from contextlib import ExitStack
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


def build_speech(kind: str, scenario: dict):
    if kind == "real":
        try:
            from app.speech.audio import AudioSpeech
            from app.speech.safe import SafeSpeech
            return SafeSpeech(AudioSpeech())
        except Exception as e:  # noqa: BLE001  패키지/장치 문제
            print(f"[연동] AudioSpeech 사용 불가 -> 더미: {e!r}")
    return DummySpeech(scenario)


def build_language(kind: str):
    if kind == "gemini":
        try:
            from app.language.gemini import GeminiLanguage
            return GeminiLanguage()
        except Exception as e:  # noqa: BLE001  키 없음/패키지 문제
            print(f"[연동] GeminiLanguage 사용 불가 -> 더미: {e!r}")
    return DummyLanguage()


def build_robot(kind: str, stack: ExitStack):
    """로봇 연결에 실패하면 DummyRobot으로 대체 (자막/대화는 계속 진행)."""
    if kind == "reachy":
        try:
            from reachy_mini import ReachyMini
            from app.robot.reachy import ReachyRobot
            return ReachyRobot(stack.enter_context(ReachyMini()))
        except Exception as e:  # noqa: BLE001  SDK 없음 / 데몬 미실행 / 연결 실패
            print(f"[연동] 로봇 연결 실패 -> 더미 로봇으로 진행: {type(e).__name__}")
    from app.robot.dummy import DummyRobot
    return DummyRobot()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sign", choices=["dummy", "webcam"], default="dummy")
    parser.add_argument("--speech", choices=["dummy", "real"], default="dummy")
    parser.add_argument("--language", choices=["dummy", "gemini"], default="dummy")
    parser.add_argument("--robot", nargs="?", const="reachy", default="dummy",
                        choices=["dummy", "reachy"], help="--robot 만 쓰면 reachy")
    parser.add_argument("--ui", choices=["console", "window"], default="console")
    args = parser.parse_args()

    path = Path(__file__).parent / "data" / "scenario.json"
    scenario = json.loads(path.read_text(encoding="utf-8"))

    with ExitStack() as stack:
        robot = build_robot(args.robot, stack)
        screen = ConsoleScreen()
        if args.ui == "window":
            from app.ui.window import WindowScreen
            screen = WindowScreen()
        pipeline = Pipeline(build_sign(args.sign, scenario),
                            build_language(args.language),
                            build_speech(args.speech, scenario),
                            robot, screen)
        if args.ui == "window":
            screen.run_with(pipeline.run)
        else:
            pipeline.run()


if __name__ == "__main__":
    main()
