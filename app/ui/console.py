LABEL = {"robot": "로봇 안내", "confirm": "확인", "customer": "손님", "pharmacist": "약사"}


class ConsoleScreen:
    def show(self, kind: str, text: str) -> None:
        print(f"[{LABEL[kind]}] {text}")
