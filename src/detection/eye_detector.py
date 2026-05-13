import cv2
import math


class EyeDetector:

    def __init__(self):

        # ===== EYE LANDMARKS =====
        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]

        # ===== EAR THRESHOLD =====
        # Lower = less false drowsy detection
        self.EAR_THRESHOLD = 0.18

        # ===== STABILITY FILTER =====
        self.closed_counter = 0

        # eye must remain closed for these many frames
        self.MIN_CONSECUTIVE_FRAMES = 2

    def euclidean_distance(self, p1, p2):

        return math.hypot(
            p2[0] - p1[0],
            p2[1] - p1[1]
        )

    def calculate_ear(self, eye):

        try:

            p1, p2, p3, p4, p5, p6 = eye

            vertical_1 = self.euclidean_distance(p2, p6)
            vertical_2 = self.euclidean_distance(p3, p5)

            horizontal = self.euclidean_distance(p1, p4)

            if horizontal == 0:
                return 0

            ear = (
                vertical_1 + vertical_2
            ) / (2.0 * horizontal)

            return ear

        except:
            return 0

    def extract_eye_points(self, landmarks, indices):

        eye_points = []

        for idx in indices:

            if idx < len(landmarks):
                eye_points.append(landmarks[idx])

        return eye_points

    def draw_eye_contours(self, frame, eye_points):

        if len(eye_points) < 6:
            return frame

        try:

            for p in eye_points:

                cv2.circle(
                    frame,
                    (int(p[0]), int(p[1])),
                    2,
                    (0, 255, 0),
                    -1
                )

            for i in range(len(eye_points)):

                p1 = eye_points[i]
                p2 = eye_points[(i + 1) % len(eye_points)]

                cv2.line(
                    frame,
                    (int(p1[0]), int(p1[1])),
                    (int(p2[0]), int(p2[1])),
                    (0, 255, 255),
                    1
                )

        except:
            pass

        return frame

    def analyze_eyes(self, frame, landmarks):

        left_eye = self.extract_eye_points(
            landmarks,
            self.LEFT_EYE
        )

        right_eye = self.extract_eye_points(
            landmarks,
            self.RIGHT_EYE
        )

        # ===== DRAW =====
        self.draw_eye_contours(frame, left_eye)
        self.draw_eye_contours(frame, right_eye)

        # ===== EAR =====
        left_ear = self.calculate_ear(left_eye)
        right_ear = self.calculate_ear(right_eye)

        avg_ear = (
            left_ear + right_ear
        ) / 2.0

        # ===== STABLE EYE DETECTION =====
        if avg_ear < self.EAR_THRESHOLD:
            self.closed_counter += 1
        else:
            self.closed_counter = 0

        eye_closed = (
            self.closed_counter >= self.MIN_CONSECUTIVE_FRAMES
        )

        return {
            "left_ear": left_ear,
            "right_ear": right_ear,
            "avg_ear": avg_ear,
            "eye_closed": eye_closed
        }