from app.interfaces import Intent


class DummyRobot:
    def gesture(self, intent: Intent) -> None:
        print(f"  [로봇] {intent.value} 몸짓")
