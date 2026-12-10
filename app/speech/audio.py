import io
import time

import pygame
import numpy as np
import sounddevice as sd

from gtts import gTTS
from faster_whisper import WhisperModel


class AudioSpeech:

    def __init__(self, model_size="small"):

        # STT 모델 설정
        self.model_size = model_size
        self.model = None

        # 마이크 설정
        self.sample_rate = 16000
        self.block_size = 1600

        # 음성 감지 설정
        self.threshold = 0.005
        self.silence_duration = 0.8
        self.wait_timeout = 10
        self.max_duration = 15

    # STT: 음성 -> 텍스트
    def listen(self) -> str:

        # 최초 실행 시 Whisper 모델 불러오기
        if self.model is None:
            print("[STT] Whisper 모델 로딩 중...")

            self.model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type="int8"
            )

        frames = []
        started = False
        silent_blocks = 0
        pre_buffer = [] # 처음 말 잘리는 것 방지

        block_duration = (
            self.block_size / self.sample_rate
        )

        print("[STT] 말씀해주세요.")

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.block_size
            ) as stream:

                wait_start = time.monotonic()
                speech_start = None

                while True:

                    data, overflowed = stream.read(
                        self.block_size
                    )

                    # 음성 크기 계산
                    volume = np.sqrt(
                        np.mean(data ** 2)
                    )

                    # 발화 시작 대기
                    if not started:

                        pre_buffer.append(data.copy())
                        pre_buffer = pre_buffer[-3:]

                        if volume > self.threshold:
                            started = True
                            speech_start = time.monotonic()

                            frames.extend(pre_buffer)

                            print("[STT] 음성 감지")

                        elif (
                            time.monotonic() - wait_start
                            >= self.wait_timeout
                        ):
                            print("[STT] 입력 시간 초과")
                            return ""

                    # 음성 녹음 중
                    else:

                        frames.append(data.copy())

                        if volume < self.threshold:
                            silent_blocks += 1
                        else:
                            silent_blocks = 0

                        # 일정 시간 조용하면 녹음 종료
                        if (
                            silent_blocks * block_duration
                            >= self.silence_duration
                        ):
                            break

                        # 최대 녹음 시간 제한
                        if (
                            time.monotonic() - speech_start
                            >= self.max_duration
                        ):
                            break

        except sd.PortAudioError as e:
            print(f"[STT 오류] {e}")
            return ""

        if not frames:
            return ""

        print("[STT] 음성 변환 중...")

        # 녹음 데이터를 하나의 배열로 합치기
        audio = np.concatenate(frames).flatten()

        start_time = time.perf_counter()

        # Faster Whisper로 한국어 음성 인식
        segments, info = self.model.transcribe(
            audio,
            language="ko",
            beam_size=1,
            vad_filter=True,
            condition_on_previous_text=False
        )

        # 인식 결과를 하나의 문자열로 합치기
        text = " ".join(
            segment.text.strip()
            for segment in segments
        ).strip()

        elapsed = time.perf_counter() - start_time

        print(f"[STT] 인식 결과: {text}")
        print(f"[STT] 변환 시간: {elapsed:.2f}초")

        return text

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


# STT 및 TTS 개별 실행 테스트
if __name__ == "__main__":

    speech = AudioSpeech()

    text = speech.listen()

    print("최종 반환값:", text)

    if text:
        speech.speak(text)