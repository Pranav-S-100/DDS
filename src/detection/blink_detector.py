class BlinkDetector:

    def __init__(self):

        # ===== BLINK DATA =====
        self.blink_count = 0
        self.closed_frames = 0

        # ===== PARAMETERS =====
        self.min_closed_frames = 2
        self.max_closed_frames = 10

        # ===== DROWSINESS =====
        self.DROWSY_FRAMES = 15

        # ===== STATE =====
        self.eye_was_closed = False

    def update(self, eye_closed):

        # ===== EYES CLOSED =====
        if eye_closed:

            self.closed_frames += 1

            # stable closed state
            if self.closed_frames >= self.min_closed_frames:
                self.eye_was_closed = True

        # ===== EYES OPEN =====
        else:

            # valid blink
            if self.eye_was_closed:

                if (
                    self.min_closed_frames
                    <= self.closed_frames
                    <= self.max_closed_frames
                ):
                    self.blink_count += 1

            # reset
            self.eye_was_closed = False
            self.closed_frames = 0

        # ===== DROWSINESS =====
        drowsy = (
            self.closed_frames >= self.DROWSY_FRAMES
        )

        return {
            "blink_count": self.blink_count,
            "closed_frames": self.closed_frames,
            "drowsy": drowsy
        }