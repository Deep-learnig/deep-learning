"""시연용 자막 창 (tkinter, 표준 라이브러리). 큰 글씨로 마지막 문장 + 최근 대화를 보여준다."""
import queue
import threading
import tkinter as tk

LABEL = {"robot": "로봇", "confirm": "확인", "customer": "손님", "pharmacist": "약사"}
COLOR = {"robot": "#555555", "confirm": "#b36b00", "customer": "#0b5cad", "pharmacist": "#1a7f37"}


class WindowScreen:
    """show()는 어느 스레드에서든 호출 가능. run_with(target)으로 target을 별도 스레드에서 돌린다."""

    def __init__(self, title: str = "Reachy 약국 통역"):
        self.q: queue.Queue = queue.Queue()
        self.root = tk.Tk()
        self.root.title(title)
        self.root.geometry("900x600")
        self.big = tk.Label(self.root, text="대기 중", font=("맑은 고딕", 36, "bold"),
                            wraplength=860, justify="center")
        self.big.pack(expand=True, fill="both", padx=20, pady=20)
        self.log = tk.Text(self.root, height=8, font=("맑은 고딕", 14), state="disabled")
        self.log.pack(fill="x", padx=20, pady=(0, 20))
        self.root.bind("<Escape>", lambda _e: self.root.destroy())
        self.root.after(100, self._poll)

    def show(self, kind: str, text: str) -> None:
        self.q.put((kind, text))

    def _poll(self) -> None:
        while not self.q.empty():
            kind, text = self.q.get()
            self.big.config(text=text, fg=COLOR.get(kind, "black"))
            self.log.config(state="normal")
            self.log.insert("end", f"[{LABEL.get(kind, kind)}] {text}\n")
            self.log.see("end")
            self.log.config(state="disabled")
        self.root.after(100, self._poll)

    def run_with(self, target) -> None:
        threading.Thread(target=target, daemon=True).start()
        self.root.mainloop()
