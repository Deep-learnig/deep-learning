
import io
import time

import pygame
from gtts import gTTS


class AudioSpeech:

    def listen(self) -> str:
        # 추후 STT 구현 예정
        return ""

    def speak(self, text: str) -> None:
        if not text.strip():
            return

        # 음성 데이터를 저장할 공간
        audio = io.BytesIO()

        # 텍스트를 한국어 음성으로 변환
        tts = gTTS(text=text, lang="ko")
        tts.write_to_fp(audio)
        audio.seek(0)

        # 음성 재생 장치 초기화
        pygame.mixer.init()

        try:
            # 음성 데이터 재생
            pygame.mixer.music.load(audio, "mp3")
            pygame.mixer.music.play()

            # 음성이 끝날 때까지 대기
            while pygame.mixer.music.get_busy():
                time.sleep(0.05)

        finally:
            # 음성 재생 장치 종료
            pygame.mixer.quit()


# TTS 개별 실행 테스트
if __name__ == "__main__":

    speech = AudioSpeech()

    speech.speak("안녕하세요.")
    speech.speak("어제부터 배가 아파요.")
    speech.speak("다시 한 번 해주세요.")
    speech.speak("이용해 주셔서 감사합니다.")
