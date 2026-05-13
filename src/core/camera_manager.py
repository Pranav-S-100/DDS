import cv2
import time


class CameraManager:

    def __init__(self, camera_index=0):

        self.camera_index = camera_index
        self.cap = None

        self._initialize_camera()

    def _initialize_camera(self):

        # Try Windows backend first
        self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)

        # Fallback if failed
        if not self.cap.isOpened():
            print("[WARNING] CAP_DSHOW failed, trying default backend...")
            self.cap = cv2.VideoCapture(self.camera_index)

        # Final check
        if not self.cap.isOpened():
            print("[ERROR] Camera failed to open.")
        else:
            print("[INFO] Camera initialized successfully.")

            # Optional tuning
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    def is_opened(self):
        return self.cap is not None and self.cap.isOpened()

    def read_frame(self):

        if not self.is_opened():
            print("[WARNING] Camera not opened. Attempting reinitialize...")
            self._reconnect()
            return None

        ret, frame = self.cap.read()

        if not ret or frame is None:
            print("[WARNING] Frame read failed. Reconnecting camera...")
            self._reconnect()
            return None

        return frame

    def _reconnect(self):

        # Release old camera
        if self.cap:
            self.cap.release()

        time.sleep(1)  # small delay

        # Try reconnect
        self._initialize_camera()

    def release(self):

        if self.cap:
            self.cap.release()
            self.cap = None
            print("[INFO] Camera released.")