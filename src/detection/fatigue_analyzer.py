class FatigueAnalyzer:

    def __init__(self):

        self.fatigue_score = 0

        self.score_history = []

        self.history_size = 15

    def smooth_score(self, score):

        self.score_history.append(score)

        if (
            len(self.score_history)
            > self.history_size
        ):

            self.score_history.pop(0)

        smoothed_score = int(
            sum(self.score_history)
            / len(self.score_history)
        )

        return smoothed_score

    def analyze(
        self,
        eye_data,
        blink_data,
        mouth_data
    ):

        score = 0

        # ===== EYE CLOSURE =====
        if eye_data["eye_closed"]:

            score += 35

        # ===== PROLONGED CLOSURE =====
        if blink_data["drowsy"]:

            score += 40

        # ===== YAWNING =====
        if mouth_data["yawn_detected"]:

            score += 25

        # ===== LIMIT =====
        score = min(score, 100)

        # ===== SMOOTHING =====
        score = self.smooth_score(score)

        self.fatigue_score = score

        # ===== STATUS =====
        status = "NORMAL"
        color = (0, 255, 0)

        if score >= 65:

            status = "CRITICAL"
            color = (0, 0, 255)

        elif score >= 60:

            status = "DROWSY"
            color = (0, 69, 255)

        elif score >= 30:

            status = "TIRED"
            color = (0, 255, 255)

        return {
            "fatigue_score": score,
            "status": status,
            "color": color
        }