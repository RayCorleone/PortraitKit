import cv2
import time
import queue
import threading


class FrameGrabber(threading.Thread):
    def __init__(self, cam_idx=0, width=None, height=None, queue_size=1):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(cam_idx)
        if width is not None:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.q = queue.Queue(maxsize=queue_size)
        self._running = True


    def run(self):
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            if not self.q.empty():  # 丢弃旧帧，只保留最新帧（避免积压）
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
            self.q.put(frame)


    def read(self, timeout=0.1):
        try:
            return True, self.q.get(timeout=timeout)
        except queue.Empty:
            return False, None


    def stop(self):
        self._running = False
        time.sleep(0.05)
        self.cap.release()
