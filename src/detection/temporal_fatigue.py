from collections import deque


class TemporalFatigue:

    def __init__(self, window_size=60):
        self.history = deque(maxlen=window_size)

    def update(self, fatigue_score):

        self.history.append(fatigue_score)

        avg_score = sum(self.history) / len(self.history)

        # 🔥 ADD THIS (CRITICAL FIX)
        recent_score = self.history[-1]

        # 🔥 RESET BOOST (fast recovery)
        if recent_score < 30:
            avg_score *= 0.6   # drop faster

        if avg_score >= 70:
            status = "CRITICAL"
        elif avg_score >= 50:
            status = "WARNING"
        else:
            status = "NORMAL"

        return {
            "temporal_score": int(avg_score),
            "recent_score": int(recent_score),
            "status": status
        }