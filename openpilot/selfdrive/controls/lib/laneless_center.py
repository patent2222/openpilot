"""Weak, bounded pull toward the lane center while steering laneless. Signs: + = right."""
import numpy as np

GAIN = 0.3          # m/s^2 per m of error
MAX_ACCEL = 0.2     # m/s^2, hard bound
AHEAD_T = 0.6       # s
DT = 0.05


class LanelessCenter:
  def __init__(self):
    self.reset()
    self.frame, self.stale, self.blink_t, self.fit = None, 0, 3.0, None

  def reset(self):
    self.weight = self.accel = self.curvature = 0.0
    self.width, self.width_age = None, 99.0

  def update(self, CS, md, enabled):
    if md.frameId == self.frame:
      self.stale += 1
      if self.stale > 30 or CS.steeringPressed or not enabled:
        self.reset()
      return self.curvature
    if self.frame is None or not 0 < md.frameId - self.frame <= 4:
      self.reset()
    self.frame, self.stale = md.frameId, 0
    blink = CS.leftBlinker or CS.rightBlinker
    self.blink_t = 0.0 if blink else self.blink_t + DT
    if (not enabled or CS.steeringPressed or md.meta.laneChangeState.raw != 0 or md.meta.desire.raw != 0
        or len(md.laneLines) != 4 or len(md.laneLineProbs) != 4):
      self.reset()
      return 0.0
    v = CS.vEgo
    self.width_age += DT
    target = 0.0
    if v > 11.0 and self.blink_t >= 3.0:
      error, prob = self.error(md, v)
      if error is not None:
        self.accel += (float(np.clip(GAIN * error, -MAX_ACCEL, MAX_ACCEL)) - self.accel) * DT / (0.2 + DT)
        target = float(np.interp(v, [11.0, 14.0], [0.0, 1.0]) * np.interp(prob, [0.5, 0.7], [0.0, 1.0]))
    self.weight = float(np.clip(target, self.weight - DT / 0.5, self.weight + DT / 2.0))
    if self.weight == 0.0:
      self.accel = 0.0
    self.curvature = self.weight * self.accel / max(v, 1.0) ** 2
    return self.curvature

  def error(self, md, v):
    if self.fit is None:
      x = np.array(md.laneLines[1].x)
      self.near = x <= 61.0
      self.fit = np.linalg.pinv(np.vander(x[self.near], 3, increasing=True))
    left, right = (np.array(md.laneLines[i].y)[self.near] for i in (1, 2))
    pl, pr = md.laneLineProbs[1], md.laneLineProbs[2]
    if not (np.isfinite(left).all() and np.isfinite(right).all() and np.isfinite(pl + pr)):
      return None, 0.0
    width = float(np.median(right - left))
    if min(pl, pr) > 0.6 and 2.8 <= width <= 4.2:
      self.width = width if self.width is None else self.width + (width - self.width) * DT / 2.0
      self.width_age = 0.0
      center, prob = (left + right) / 2.0, min(pl, pr)
    elif self.width is not None and self.width_age < 5.0 and max(pl, pr) > 0.7:
      center = left + self.width / 2.0 if pl > pr else right - self.width / 2.0
      prob = max(pl, pr)
    else:
      return None, 0.0
    c0, c1, c2 = self.fit @ center
    if abs(c0) > 1.2:
      return None, 0.0
    # 1.8 * c2: heading offset of the fit in a curve, measured from IONIQ 6 logs
    return float(c0 + (c1 + 1.8 * c2) * v * AHEAD_T), prob
