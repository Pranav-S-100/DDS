import cv2


class UIManager:

    @staticmethod
    def draw_ui(frame, fps):

        height, width = frame.shape[:2]

        # ===== HEADER =====
        cv2.rectangle(frame, (0, 0), (width, 60), (18, 18, 18), -1)

        # ===== FOOTER =====
        cv2.rectangle(frame, (0, height - 40), (width, height), (18, 18, 18), -1)

        # ===== TITLE =====
        cv2.putText(
            frame,
            "REAL-TIME DROWSINESS DETECTION SYSTEM",
            (20, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2
        )

        # ===== STATUS =====
        cv2.putText(
            frame,
            "STATUS : AI FATIGUE MONITORING ACTIVE",
            (20, height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

        # ===== FPS =====
        cv2.putText(
            frame,
            f"FPS : {int(fps)}",
            (width - 140, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        # ===== SHORTCUTS =====
        cv2.putText(
            frame,
            "ESC : EXIT | S : SCREENSHOT | R : RECORD",
            (width - 520, height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )

        return frame

    @staticmethod
    def draw_face_detection(frame, detections):

        for detection in detections:

            x, y, w, h = detection["bbox"]
            confidence = detection["confidence"]

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            center_x = x + w // 2
            center_y = y + h // 2

            cv2.circle(frame, (center_x, center_y), 4, (0, 255, 255), -1)

            cv2.putText(
                frame,
                f"{confidence}%",
                (x, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        return frame

    @staticmethod
    def draw_eye_status(frame, eye_data):

        avg_ear = eye_data["avg_ear"]
        eye_closed = eye_data["eye_closed"]

        status = "AWAKE"
        color = (0, 255, 0)

        if eye_closed:
            status = "DROWSY"
            color = (0, 0, 255)

        cv2.rectangle(frame, (20, 80), (320, 170), (25, 25, 25), -1)
        cv2.rectangle(frame, (20, 80), (320, 170), color, 2)

        cv2.putText(frame, f"EAR : {avg_ear:.2f}", (40, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        cv2.putText(frame, status, (40, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        return frame

    @staticmethod
    def draw_blink_status(frame, blink_data):

        blink_count = blink_data["blink_count"]
        closed_frames = blink_data["closed_frames"]
        drowsy = blink_data["drowsy"]

        status = "NORMAL"
        color = (0, 255, 0)

        if drowsy:
            status = "DROWSY"
            color = (0, 0, 255)

        cv2.rectangle(frame, (20, 190), (320, 300), (25, 25, 25), -1)
        cv2.rectangle(frame, (20, 190), (320, 300), color, 2)

        cv2.putText(frame, f"BLINKS : {blink_count}", (40, 230),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, f"CLOSED : {closed_frames}", (40, 265),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        cv2.putText(frame, status, (40, 295),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        return frame

    @staticmethod
    def draw_yawn_status(frame, mouth_data):

        mar = mouth_data["mar"]
        yawn_detected = mouth_data["yawn_detected"]
        yawn_count = mouth_data["yawn_count"]

        status = "NORMAL"
        color = (0, 255, 0)

        if yawn_detected:
            status = "YAWNING"
            color = (0, 0, 255)

        cv2.rectangle(frame, (20, 310), (320, 420), (25, 25, 25), -1)
        cv2.rectangle(frame, (20, 310), (320, 420), color, 2)

        cv2.putText(frame, f"MAR : {mar:.2f}", (40, 345),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, f"YAWNS : {yawn_count}", (40, 380),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, status, (40, 410),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        return frame

    @staticmethod
    def draw_fatigue_status(frame, fatigue_data):

        score = fatigue_data["fatigue_score"]
        status = fatigue_data["status"]
        color = fatigue_data["color"]

        cv2.rectangle(frame, (400, 80), (900, 220), (25, 25, 25), -1)
        cv2.rectangle(frame, (400, 80), (900, 220), color, 3)

        cv2.putText(frame, "FATIGUE SCORE", (430, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

        cv2.putText(frame, f"{score}%", (430, 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3)

        cv2.putText(frame, status, (600, 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        bar_width = int((score / 100) * 400)

        cv2.rectangle(frame, (430, 190), (830, 200), (60, 60, 60), -1)
        cv2.rectangle(frame, (430, 190), (430 + bar_width, 200), color, -1)

        return frame

    @staticmethod
    def draw_temporal_status(frame, temporal_data):

        score = temporal_data["temporal_score"]
        recent = temporal_data["recent_score"]
        status = temporal_data["status"]

        color = (0, 255, 0)

        if status == "WARNING":
            color = (0, 255, 255)
        elif status == "CRITICAL":
            color = (0, 0, 255)

        cv2.rectangle(frame, (400, 240), (900, 400), (25, 25, 25), -1)
        cv2.rectangle(frame, (400, 240), (900, 400), color, 3)

        cv2.putText(frame, "TEMPORAL ANALYSIS", (430, 280),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

        cv2.putText(frame, f"AVG : {score}%", (430, 320),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, f"RECENT : {recent}%", (430, 350),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, status, (430, 380),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        return frame

    # ===== NEW HEAD POSE PANEL =====
    @staticmethod
    def draw_head_pose(frame, head_status):

        status, color = head_status

        cv2.rectangle(frame, (400, 410), (900, 500), (25, 25, 25), -1)
        cv2.rectangle(frame, (400, 410), (900, 500), color, 2)

        cv2.putText(frame, "HEAD POSE", (430, 440),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        cv2.putText(frame, f"STATUS : {status}", (430, 480),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

        return frame

    @staticmethod
    def draw_alert(frame):

        height, width = frame.shape[:2]

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, height), (0, 0, 255), -1)

        frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)

        cv2.rectangle(frame, (150, 120), (width - 150, height - 120), (0, 0, 255), 4)

        cv2.putText(
            frame,
            "DROWSINESS ALERT!",
            (width // 2 - 250, height // 2 - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (255, 255, 255),
            4
        )

        cv2.putText(
            frame,
            "PLEASE WAKE UP",
            (width // 2 - 200, height // 2 + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (255, 255, 255),
            3
        )

        return frame