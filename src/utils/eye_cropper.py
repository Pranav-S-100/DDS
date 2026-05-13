import cv2


class EyeCropper:

    # Left & right eye indices (MediaPipe)
    LEFT_EYE = [33, 133, 160, 159, 158, 157, 173]
    RIGHT_EYE = [362, 263, 387, 386, 385, 384, 398]

    @staticmethod
    def crop_eye(frame, landmarks, eye_indices):

        h, w, _ = frame.shape

        points = []

        for idx in eye_indices:
            x, y = landmarks[idx]
            points.append((x, y))

        x_coords = [p[0] for p in points]
        y_coords = [p[1] for p in points]

        x_min = max(min(x_coords) - 5, 0)
        x_max = min(max(x_coords) + 5, w)

        y_min = max(min(y_coords) - 5, 0)
        y_max = min(max(y_coords) + 5, h)

        eye = frame[y_min:y_max, x_min:x_max]

        if eye.size == 0:
            return None

        return eye