"""Air drawing with a colored pen cap (Python + OpenCV).

  python air_draw.py               # live camera
  python air_draw.py --demo        # no camera: synthetic test, saves air_demo.png

Keys: s = learn the color inside the center box, SPACE = pen on/off
      z = undo, c = clear, m = show what is detected, p = save, q = quit
      1/2/3 = ink color (red/green/blue)
"""
import argparse
import math

import cv2
import numpy as np

INKS = {ord("1"): (0, 0, 255), ord("2"): (0, 170, 0), ord("3"): (255, 0, 0)}
MIN_AREA, MAX_JUMP = 300, 120


def color_range(hsv_pixels):
    """HSV range around the median color; hue may wrap around 180."""
    h, s, v = np.median(hsv_pixels.reshape(-1, 3), axis=0)
    return int(h), max(int(s) - 60, 110), max(int(v) - 90, 50)


def color_mask(frame, target):
    h, s_min, v_min = target
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    diff = np.abs(hsv[:, :, 0].astype(np.int16) - h)
    diff = np.minimum(diff, 180 - diff)
    mask = ((diff <= 8) & (hsv[:, :, 1] >= s_min) & (hsv[:, :, 2] >= v_min)).astype(np.uint8) * 255
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def find_tip(frame, target, last=None):
    """Center of the cap. Once tracking, ignore blobs far from the last position."""
    contours, _ = cv2.findContours(color_mask(frame, target), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_AREA:
            continue
        m = cv2.moments(c)
        point = (int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"]))
        if last is None or math.dist(point, last) < MAX_JUMP:
            found.append((area, point))
    return max(found)[1] if found else None


class Painter:
    def __init__(self, shape):
        self.canvas = np.zeros(shape, np.uint8)
        self.history = []  # canvas copies for undo
        self.last = None
        self.ink = INKS[ord("1")]
        self.pen = True
        self.drawing = False
        self.missed = 0

    def update(self, tip):
        if tip is None:
            self.missed += 1
            self.drawing = False
            if self.missed > 5:  # lost for a while: search the whole frame again
                self.last = None
            return
        self.missed = 0
        if self.last is not None:  # smoothing against hand shake
            tip = (round(0.5 * tip[0] + 0.5 * self.last[0]), round(0.5 * tip[1] + 0.5 * self.last[1]))
        if self.pen and self.last is not None:
            if not self.drawing:
                self.history = self.history[-19:] + [self.canvas.copy()]
                self.drawing = True
            cv2.line(self.canvas, self.last, tip, self.ink, 6, cv2.LINE_AA)
        else:
            self.drawing = False
        self.last = tip

    def undo(self):
        if self.history:
            self.canvas = self.history.pop()
            self.drawing = False

    def render(self, frame):
        out = frame.copy()
        drawn = self.canvas.any(axis=2)
        out[drawn] = self.canvas[drawn]
        if self.last:
            cv2.circle(out, self.last, 12, (0, 255, 255), 2 if self.pen else 1)
        return out


def camera(index):
    cap = cv2.VideoCapture(index)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Cannot open camera")
    painter, target, show_mask = Painter(frame.shape), None, False
    painter.pen = False  # press SPACE to start drawing
    while ok:
        frame = cv2.flip(frame, 1)  # mirror, so drawing feels natural
        h, w = frame.shape[:2]
        box = (w // 2 - 20, h // 2 - 20, w // 2 + 20, h // 2 + 20)
        if target:
            painter.update(find_tip(frame, target, painter.last))
        out = painter.render(frame)
        if not target:
            cv2.rectangle(out, box[:2], box[2:], (255, 255, 255), 2)
            cv2.putText(out, "Put the cap in the box and press s", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        else:
            status = "PEN ON" if painter.pen else "PEN OFF - press SPACE"
            cv2.putText(out, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if show_mask and target:
            out = cv2.cvtColor(color_mask(frame, target), cv2.COLOR_GRAY2BGR)
        cv2.imshow("Air Draw", out)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            roi = frame[box[1]:box[3], box[0]:box[2]]
            target = color_range(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV))
            painter.last, painter.pen = None, False
        elif key == ord(" "):
            painter.pen = not painter.pen
        elif key == ord("z"):
            painter.undo()
        elif key == ord("m"):
            show_mask = not show_mask
        elif key == ord("c"):
            painter.history.append(painter.canvas.copy())
            painter.canvas[:] = 0
        elif key == ord("p"):
            cv2.imwrite("drawing.png", out)
        elif key in INKS:
            painter.ink = INKS[key]
        ok, frame = cap.read()
    cap.release()
    cv2.destroyAllWindows()


def demo():
    """A blue 'cap' moves along a heart shape over a noisy background."""
    rng = np.random.default_rng(1)
    painter = Painter((480, 640, 3))
    cap_color = (220, 90, 20)
    target = color_range(cv2.cvtColor(np.full((10, 10, 3), cap_color, np.uint8), cv2.COLOR_BGR2HSV))
    errors, frames = [], 240
    for i in range(frames):
        t = 2 * math.pi * i / (frames - 1)
        x = int(320 + 11 * 16 * math.sin(t) ** 3)
        y = int(230 - 11 * (13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)))
        frame = np.clip(150 + rng.normal(0, 12, (480, 640, 3)), 0, 255).astype(np.uint8)
        cv2.circle(frame, (x, y), 18, cap_color, -1)
        cv2.circle(frame, (90, 90), 45, (110, 140, 200), -1)  # skin-like distractor
        tip = find_tip(frame, target, painter.last)
        if tip:
            errors.append(math.dist(tip, (x, y)))
        painter.update(tip)
    print(f"frames={frames} detected={len(errors)} mean_error={np.mean(errors):.2f}px max_error={max(errors):.2f}px")
    cv2.imwrite("air_demo.png", painter.render(frame))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demo", action="store_true")
    p.add_argument("--camera", type=int, default=0)
    a = p.parse_args()
    demo() if a.demo else camera(a.camera)
