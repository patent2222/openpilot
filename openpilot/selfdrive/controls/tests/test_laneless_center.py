from types import SimpleNamespace as NS
import numpy as np
import pytest
from openpilot.selfdrive.controls.lib.laneless_center import LanelessCenter, MAX_ACCEL

X = [192 * (i / 32) ** 2 for i in range(33)]
E0 = NS(raw=0)


def md(frame, off=0., probs=(0., .95, .95, 0.), width=3.3, lc=0, desire=0, nan=False):
  """off: car right of the lane center (m)"""
  y = [[-width / 2 - off + (i - 1) * width] * 33 for i in range(4)]
  if nan:
    y[1][3] = float('nan')
  return NS(frameId=frame, laneLines=[NS(x=X, y=v) for v in y], laneLineProbs=list(probs),
            meta=NS(laneChangeState=NS(raw=lc), desire=NS(raw=desire)))


def cs(v=22., **kw):
  return NS(**({'vEgo': v, 'leftBlinker': False, 'rightBlinker': False, 'steeringPressed': False} | kw))


def run(c, n, start=0, CS=None, enabled=True, **kw):
  out = []
  for f in range(start, start + n):
    for _ in range(5):  # controlsd runs at 100 Hz, the model at 20 Hz
      out.append(c.update(CS or cs(), md(f, **kw), enabled))
  return np.array(out) * (CS or cs()).vEgo ** 2


def test_pulls_toward_the_center_from_both_sides():
  assert run(LanelessCenter(), 100, off=.4)[-1] == pytest.approx(-.12, abs=.005)
  assert run(LanelessCenter(), 100, off=-.4)[-1] == pytest.approx(.12, abs=.005)
  assert run(LanelessCenter(), 100)[-1] == pytest.approx(0, abs=1e-6)


def test_is_bounded_and_never_steps():
  a = run(LanelessCenter(), 200, off=1.1)
  assert abs(a).max() <= MAX_ACCEL + 1e-9 and abs(np.diff(a)).max() < .03


@pytest.mark.parametrize('kw', [dict(enabled=False), dict(CS=cs(10.)), dict(CS=cs(steeringPressed=True)), dict(CS=cs(leftBlinker=True)),
                                dict(lc=1), dict(desire=3), dict(off=1.5), dict(width=5.5), dict(probs=(0, .3, .3, 0)), dict(nan=True)])
def test_off(kw):
  assert not run(LanelessCenter(), 100, **({'off': .4} | kw)).any()


@pytest.mark.parametrize('kw', [dict(enabled=False), dict(CS=cs(steeringPressed=True)), dict(lc=1)])
def test_releases_at_once(kw):
  c = LanelessCenter()
  run(c, 100, off=.4)
  assert run(c, 1, start=100, off=.4, **kw)[0] == 0


def test_gap_or_frozen_model_releases():
  c = LanelessCenter()
  run(c, 100, off=.4)
  assert abs(run(c, 1, start=130, off=.4)[-1]) < .01
  c = LanelessCenter()
  run(c, 100, off=.4)
  assert [c.update(cs(), md(99, off=.4), True) for _ in range(40)][-1] == 0


def test_one_weak_line_uses_the_other_and_times_out():
  c = LanelessCenter()
  run(c, 100, off=.4)
  a = run(c, 200, start=100, off=.4, probs=(0, .3, .9, 0))
  assert a[200] == pytest.approx(-.12, abs=.01) and a[-1] == 0
