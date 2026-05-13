import cv2
import math
import numpy as np


class MouthDetector:

    def __init__(self):

        self.MOUTH_POINTS = [61, 13, 291, 14]

        self.MAR_THRESHOLD = 0.45
        self.MIN_YAWN_FRAMES = 10

        self.yawn_count = 0
        self.yawning = False
        self.open_frames = 0

        self.frame_counter = 0
        self.last_yawn_frame = 0

        self.YAWN_COOLDOWN = 30
        self.YAWN_RESET_FRAMES = 150

    def euclidean_distance(self, p1, p2):
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

    def calculate_mar(self, pts):

        try:
            left, top, right, bottom = pts
            v = self.euclidean_distance(top, bottom)
            h = self.euclidean_distance(left, right)

            if h == 0:
                return 0

            return v / h
        except:
            return 0

    def extract_mouth_points(self, landmarks):
        return [landmarks[i] for i in self.MOUTH_POINTS if i < len(landmarks)]

    def draw_mouth(self, frame, pts):

        if len(pts) < 4:
            return frame

        try:
            # 🔥 SAFE CONVERSION (THIS FIXES YOUR ERROR)
            np_pts = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))

            cv2.polylines(frame, [np_pts], True, (255, 0, 255), 2)

            for p in pts:
                cv2.circle(frame, (int(p[0]), int(p[1])), 3, (255, 0, 255), -1)

        except Exception as e:
            print("MOUTH DRAW ERROR:", e)

        return frame

    def analyze_mouth(self, frame, landmarks):

        self.frame_counter += 1

        pts = self.extract_mouth_points(landmarks)
        self.draw_mouth(frame, pts)

        mar = self.calculate_mar(pts)

        if self.frame_counter - self.last_yawn_frame > self.YAWN_RESET_FRAMES:
            self.yawn_count = 0

        if mar > self.MAR_THRESHOLD:
            self.open_frames += 1

            if self.open_frames >= self.MIN_YAWN_FRAMES:
                self.yawning = True
        else:
            if self.yawning:
                if (self.frame_counter - self.last_yawn_frame) > self.YAWN_COOLDOWN:
                    self.yawn_count += 1
                    self.last_yawn_frame = self.frame_counter

            self.open_frames = 0
            self.yawning = False

        return {
            "mar": mar,
            "yawn_detected": self.yawning,
            "yawn_count": self.yawn_count
        }