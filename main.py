import argparse
import json
from pathlib import Path

from app.language.dummy import DummyLanguage
from app.pipeline import Pipeline
from app.sign.dummy import DummySign
from app.speech.dummy import DummySpeech
from app.ui.console import ConsoleScreen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", action="store_true", help="Reachy Mini(또는 시뮬레이터) 사용")
    args = parser.parse_args()

    path = Path(__file__).parent / "data" / "scenario.json"
    scenario = json.loads(path.read_text(encoding="utf-8"))

    def run(robot):
        Pipeline(DummySign(scenario), DummyLanguage(), DummySpeech(scenario),
                 robot, ConsoleScreen()).run()

    if args.robot:
        from reachy_mini import ReachyMini
        from app.robot.reachy import ReachyRobot
        with ReachyMini() as mini:
            run(ReachyRobot(mini))
    else:
        from app.robot.dummy import DummyRobot
        run(DummyRobot())


if __name__ == "__main__":
    main()
