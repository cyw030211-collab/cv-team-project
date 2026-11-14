"""시작: 사람 추적 및 공 검출 / +, -: 배속 조절 / Esc: 종료.

실행: python 텀프.py
다른 영상: python 텀프.py --source test2.mp4
빠른 처리: python 텀프.py --imgsz 640
"""

import argparse
import colorsys
import math
import time
import tkinter as tk
from collections import deque
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace

BASE_DIR = Path(__file__).resolve().parent
PLAYBACK_SPEEDS = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


class PersonDetectionApp:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.model = self.capture = self.writer = None
        self.person_tracker = None
        self.after_id = self.photo = None
        self.running = False
        self.frame_count = 0
        self.source_frame_count = 0
        self.frame_advance = 1
        self.last_tick = None
        self.frame_fraction = 0.0
        self.last_annotated_frame = None
        self.speed_index = 2
        self.track_history = {}
        self.last_seen = {}
        self.source = self.resolve_path(args.source)
        root.title("YOLO 사람 추적 및 공 검출")
        root.geometry("1100x750")
        root.minsize(640, 480)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", self.close)
        # 일반 키보드(Shift+= 포함)와 숫자 키패드의 +/-를 모두 지원합니다.
        for key in ("<KeyPress-plus>", "<KeyPress-equal>", "<KeyPress-KP_Add>"):
            root.bind(key, lambda event: self.change_speed(1))
        for key in ("<KeyPress-minus>", "<KeyPress-underscore>", "<KeyPress-KP_Subtract>"):
            root.bind(key, lambda event: self.change_speed(-1))

        controls = ttk.Frame(root, padding=12)
        controls.pack(fill=tk.X)
        self.start_button = ttk.Button(controls, text="시작", command=self.start)
        self.start_button.pack(side=tk.LEFT, padx=(0, 8))
        self.select_button = ttk.Button(controls, text="영상 선택", command=self.select_video)
        self.select_button.pack(side=tk.LEFT, padx=(0, 12))
        self.filename = tk.StringVar(value=self.source.name)
        ttk.Label(controls, textvariable=self.filename).pack(side=tk.LEFT)
        speed_controls = ttk.Frame(controls, padding=(16, 0))
        speed_controls.pack(side=tk.LEFT)
        ttk.Button(speed_controls, text="−", width=3, command=lambda: self.change_speed(-1)).pack(
            side=tk.LEFT
        )
        self.speed_label = tk.StringVar(value="1x")
        ttk.Label(speed_controls, textvariable=self.speed_label, width=7, anchor=tk.CENTER).pack(
            side=tk.LEFT
        )
        ttk.Button(speed_controls, text="+", width=3, command=lambda: self.change_speed(1)).pack(
            side=tk.LEFT
        )
        ttk.Label(controls, text="Esc: 영상 종료").pack(side=tk.RIGHT)
        self.canvas = tk.Canvas(root, bg="#151515", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=12)
        self.image_id = self.canvas.create_image(0, 0, anchor=tk.CENTER)
        self.status = tk.StringVar(value="시작: 재생 · + / -: 배속 조절 (0.25~4배) · Esc: 종료")
        ttk.Label(root, textvariable=self.status, padding=12).pack(fill=tk.X)

    @staticmethod
    def resolve_path(value):
        path = Path(value)
        return path if path.is_absolute() else BASE_DIR / path

    @property
    def playback_speed(self):
        return PLAYBACK_SPEEDS[self.speed_index]

    def change_speed(self, direction):
        self.speed_index = max(0, min(len(PLAYBACK_SPEEDS) - 1, self.speed_index + direction))
        self.speed_label.set(f"{self.playback_speed:g}x")
        # 변경 직후 이전 배속의 시간 간격이 누적되지 않게 합니다.
        self.last_tick = None
        self.frame_fraction = 0.0
        return "break"

    def select_video(self):
        filename = filedialog.askopenfilename(
            parent=self.root,
            title="검출할 영상 선택",
            initialdir=BASE_DIR,
            filetypes=[("영상 파일", "*.mp4 *.avi *.mov *.mkv *.webm"), ("모든 파일", "*.*")],
        )
        if filename:
            self.source = Path(filename)
            self.filename.set(self.source.name)

    def start(self):
        if self.running:
            return
        if not self.source.is_file():
            messagebox.showerror(
                "영상 없음",
                f"영상을 찾을 수 없습니다.\n{self.source}\n영상 선택 버튼으로 파일을 선택하세요.",
                parent=self.root,
            )
            return
        self.output = (
            self.resolve_path(self.args.output)
            if self.args.output
            else self.source.with_name(f"{self.source.stem}_tracking.mp4")
        )
        if self.output.resolve() == self.source.resolve() or self.output.suffix.lower() != ".mp4":
            messagebox.showerror(
                "저장 경로 오류", "출력은 입력과 다른 .mp4 파일이어야 합니다.", parent=self.root
            )
            return
        self.start_button.configure(state=tk.DISABLED)
        self.select_button.configure(state=tk.DISABLED)
        self.running = True
        self.frame_count = 0
        self.source_frame_count = 0
        self.frame_advance = 1
        self.last_tick = None
        self.frame_fraction = 0.0
        self.last_annotated_frame = None
        self.track_history.clear()
        self.last_seen.clear()
        self.status.set("모델을 준비하고 있습니다…")
        self.after_id = self.root.after(20, self.prepare_video)

    def prepare_video(self):
        self.after_id = None
        try:
            self.capture = cv2.VideoCapture(str(self.source))
            if not self.capture.isOpened():
                raise RuntimeError(f"영상을 열 수 없습니다: {self.source}")
            fps = self.capture.get(cv2.CAP_PROP_FPS)
            self.fps = fps if math.isfinite(fps) and fps > 0 else 30.0
            self.total_frames = max(0, int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT)))
            # 최초 실행 시 가중치 다운로드, 이후에는 저장된 파일 사용.
            if self.model is None:
                self.model = YOLO(str(BASE_DIR / "yolo11n.pt"))
            # 사람 검출 결과만 추적기에 전달하여 공과 사람의 ID가 섞이지 않게 합니다.
            # 새 영상/재시작 시 추적기를 새로 만들어 이전 ID를 초기화합니다.
            config = IterableSimpleNamespace(**YAML.load(str(BASE_DIR / "person_tracker.yaml")))
            self.person_tracker = BYTETracker(args=config)
            self.after_id = self.root.after(1, self.next_frame)
        except Exception as error:
            self.show_error(error)

    def read_playback_frame(self, now):
        """실제 경과 시간과 설정 배속에 맞춰 다음 표시 프레임을 읽습니다."""
        advance = 1
        if self.last_tick is not None:
            frame_budget = (
                now - self.last_tick
            ) * self.fps * self.playback_speed + self.frame_fraction
            advance = max(1, int(frame_budget + 1e-6))
            self.frame_fraction = max(0.0, frame_budget - advance)
        self.last_tick = now
        if self.total_frames:
            remaining = self.total_frames - self.source_frame_count
            if remaining <= 0:
                return False, None
            advance = min(advance, remaining)
        self.frame_advance = 0
        # YOLO 연산이 재생 속도를 따라가지 못하면 중간 프레임의 추론을 생략합니다.
        for _ in range(advance - 1):
            if not self.capture.grab():
                return False, None
            self.source_frame_count += 1
            self.frame_advance += 1
        ok, frame = self.capture.read()
        if ok:
            self.source_frame_count += 1
            self.frame_advance += 1
        return ok, frame

    def write_playback_frame(self, frame):
        # 저장 영상은 원래 FPS와 길이를 유지하며, 생략 구간에는 직전 표시 프레임을 넣습니다.
        if self.last_annotated_frame is not None:
            for _ in range(self.frame_advance - 1):
                self.writer.write(self.last_annotated_frame)
        self.writer.write(frame)
        self.last_annotated_frame = frame.copy()

    def next_frame(self):
        self.after_id = None
        if not self.running:
            return
        started = time.perf_counter()
        try:
            ok, frame = self.read_playback_frame(started)
            if not ok:
                if self.frame_count == 0:
                    raise RuntimeError("영상에서 읽을 수 있는 프레임이 없습니다.")
                self.stop()
                self.status.set(
                    f"재생 완료 · {self.source_frame_count}프레임 / 분석 {self.frame_count}회"
                    f" · 저장: {self.output.name}"
                )
                return
            frame, person_count, tracked_count, ball_count = self.track_people(frame)
            if self.writer is None:
                self.output.parent.mkdir(parents=True, exist_ok=True)
                height, width = frame.shape[:2]
                self.writer = cv2.VideoWriter(
                    str(self.output), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (width, height)
                )
                if not self.writer.isOpened():
                    raise RuntimeError(f"결과 영상을 저장할 수 없습니다: {self.output}")
            self.write_playback_frame(frame)
            self.frame_count += 1

            # 창 안에 영상 전체가 들어가도록 화면 표시 크기만 조정.
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            width, height = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
            image.thumbnail((width, height), Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(image)
            self.canvas.coords(self.image_id, width // 2, height // 2)
            self.canvas.itemconfigure(self.image_id, image=self.photo)
            video_seconds = self.source_frame_count / self.fps
            self.status.set(
                f"{self.playback_speed:g}배속 · {video_seconds:.1f}초"
                f" · 사람 {person_count}명 / 추적 {tracked_count}명 · 공 {ball_count}개"
                " · + / -: 배속 · Esc: 종료"
            )
            # 고배속에서는 대기 시간을 줄이고, 연산이 느리면 다음 회차에 프레임을 생략합니다.
            elapsed_ms = (time.perf_counter() - started) * 1000
            delay = max(1, round(1000 / (self.fps * self.playback_speed) - elapsed_ms))
            self.after_id = self.root.after(delay, self.next_frame)
        except Exception as error:
            self.show_error(error)

    def track_people(self, frame):
        # 한 번의 추론으로 사람(0)과 sports ball(32)을 함께 검출합니다.
        result = self.model.predict(
            frame,
            classes=[0, 32],
            conf=min(self.args.conf, self.args.ball_conf),
            imgsz=self.args.imgsz,
            verbose=False,
        )[0]
        detections = result.boxes
        people = detections[(detections.cls == 0) & (detections.conf >= self.args.conf)]
        balls = detections[(detections.cls == 32) & (detections.conf >= self.args.ball_conf)]
        # 프레임마다 같은 추적기를 사용해 사람 ID를 유지합니다. 공은 별도 검출만 합니다.
        # 생략한 프레임만큼 추적 시간도 진행시켜 이동 예측과 소실 판정을 갱신합니다.
        empty_people = people[:0].cpu().numpy()
        for _ in range(self.frame_advance - 1):
            self.person_tracker.update(empty_people, frame)
        tracks = self.person_tracker.update(people.cpu().numpy(), frame)
        person_boxes = Boxes(tracks[:, :-1], frame.shape[:2]) if len(tracks) else people
        frame_number = self.source_frame_count
        history_frames = max(1, round(self.fps * 3))
        tracked_count = 0
        for box in person_boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            color, label = (0, 255, 0), "person"
            if box.id is not None:
                track_id = int(box.id.item())
                tracked_count += 1
                # ID별로 일정한 색상을 사용합니다 (OpenCV는 BGR 순서).
                red, green, blue = colorsys.hsv_to_rgb((track_id * 0.618034) % 1, 0.75, 1)
                color = (int(blue * 255), int(green * 255), int(red * 255))
                label = f"ID {track_id}"
                history = self.track_history.setdefault(track_id, deque(maxlen=90))
                # 사람 박스의 아래쪽 중앙을 이동 경로의 기준점으로 사용합니다.
                history.append((frame_number, (x1 + x2) // 2, y2))
                self.last_seen[track_id] = frame_number
                while history and frame_number - history[0][0] >= history_frames:
                    history.popleft()
                for previous, current in zip(history, list(history)[1:], strict=False):
                    # 검출이 끊긴 구간은 직선으로 이어 붙이지 않습니다.
                    if current[0] - previous[0] == self.frame_advance:
                        cv2.line(frame, previous[1:], current[1:], color, 2)
                cv2.circle(frame, ((x1 + x2) // 2, y2), 3, color, -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            text_position = (max(0, x1), max(15, y1 - 6))
            cv2.putText(frame, label, text_position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(frame, label, text_position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # 오래 사라진 사람의 경로를 정리하여 메모리가 계속 늘지 않게 합니다.
        for track_id in list(self.last_seen):
            if frame_number - self.last_seen[track_id] >= history_frames:
                del self.last_seen[track_id]
                del self.track_history[track_id]
        # 공은 노란 박스와 원으로 강조합니다. 여러 공이 있으면 각각 표시합니다.
        for box in balls:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            color = (0, 255, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            radius = max(8, (max(x2 - x1, y2 - y1) // 2) + 4)
            cv2.circle(frame, center, radius, color, 2)
            position = (max(0, x1), max(15, y1 - 8))
            label = f"Ball {float(box.conf.item()):.2f}"
            cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        cv2.putText(
            frame,
            f"People: {len(person_boxes)}  Tracked: {tracked_count}  Balls: {len(balls)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )
        return frame, len(person_boxes), tracked_count, len(balls)

    def stop(self):
        self.running = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        self.start_button.configure(state=tk.NORMAL)
        self.select_button.configure(state=tk.NORMAL)

    def show_error(self, error):
        self.stop()
        self.status.set("오류가 발생했습니다. 영상을 확인한 뒤 다시 시작하세요.")
        messagebox.showerror("사람 검출 오류", str(error), parent=self.root)

    def close(self, event=None):
        self.stop()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="시작 버튼으로 YOLO 사람 추적 및 공 검출")
    parser.add_argument("--source", default="test3.mp4", help="입력 영상 경로")
    parser.add_argument("--output", help="결과 MP4 경로 (기본: 입력이름_tracking.mp4, 오디오 제외)")
    parser.add_argument(
        "--conf", type=float, default=0.1, help="추적에 사용할 검출 신뢰도 기준 (0~1)"
    )
    parser.add_argument("--ball-conf", type=float, default=0.25, help="공 검출 신뢰도 기준 (0~1)")
    parser.add_argument(
        "--imgsz", type=int, default=1920, help="검출 입력 크기 (작은 사람: 1920, 빠른 처리: 640)"
    )
    parser.add_argument("--show", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 0 < args.conf <= 1:
        parser.error("--conf는 0보다 크고 1 이하이어야 합니다.")
    if not 0 < args.ball_conf <= 1:
        parser.error("--ball-conf는 0보다 크고 1 이하이어야 합니다.")
    if args.imgsz < 32:
        parser.error("--imgsz는 32 이상이어야 합니다.")
    root = tk.Tk()
    PersonDetectionApp(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
