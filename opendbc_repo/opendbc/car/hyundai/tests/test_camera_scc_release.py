"""The camera's stock SCC must not stay active while openpilot cruise is off (false departure alerts while driving)."""
from types import SimpleNamespace

import pytest

from opendbc.car.hyundai import hyundaicanfd
from opendbc.car.hyundai.values import HyundaiFlags

CANCEL = 4


class Camera:
  """Stock SCC as logged on an IONIQ 6: MAIN activates it, CANCEL ends it (MAIN stays on), SET activates it again."""
  def __init__(self, main=False, acc=0):
    self.main, self.acc, self.last = main, acc, (0, 0)

  def press(self, values):
    main, button = values.get("ADAPTIVE_CRUISE_MAIN_BTN", 0), values["CRUISE_BUTTONS"]
    if main and not self.last[0]:
      self.main, self.acc = not self.main, 0 if self.main else 1
    if button != self.last[1]:
      if button == CANCEL and self.main:
        self.acc = 4 if self.acc in (1, 2) else 1  # pause/resume toggles: a press in the wrong state re-activates SCC
      elif button == 2 and self.main:
        self.acc = 1
    self.last = (main, button)


@pytest.fixture
def run(monkeypatch):
  sent = []
  packer = SimpleNamespace(make_can_msg=lambda name, bus, values, **kw: sent.append((name, bus, dict(values))) or (0, b"", bus))
  CAN = SimpleNamespace(ECAN=0, CAM=2)
  for attr in ("_lane_line_check", "_cluster_display", "_traffic_background"):
    monkeypatch.setattr(hyundaicanfd.create_ccnc_messages, attr, 0, raising=False)
  monkeypatch.setattr(hyundaicanfd.create_ccnc_messages, "_camera_sync", SimpleNamespace(
    note_driver=lambda *a: None, button=lambda *a: 0), raising=False)

  def go(camera, seconds, *, enabled=False, v_ego=10., button=0, long=True, **cs_kw):
    CP = SimpleNamespace(flags=HyundaiFlags.CAMERA_SCC.value, openpilotLongitudinalControl=long, carFingerprint=None)
    out = SimpleNamespace(vEgo=v_ego, canValid=True, gearShifter="drive", brakePressed=False,
                          brakeHoldActive=cs_kw.pop("hold", False), parkingBrake=False)
    presses = []
    # 50 Hz button frames only; offset skips the 20 Hz display block and the once-per-second parameter read
    for frame in range(2, int(seconds * 100), 2):
      if frame % 5 == 0:
        continue
      CS = SimpleNamespace(out=out, scc_control={"InfoDisplay": 0}, lfahda_cluster={"HDA_CntrlModSta": 0, "HDA_LFA_SymSta": 1},
                           cruise_buttons_alt2=None, cruise_buttons_msg={"LFA_BTN": 0, "CRUISE_BUTTONS": button},
                           cruise_btns_msg_canfd="CRUISE_BUTTONS", MainMode_ACC=camera.main, ACCMode=camera.acc,
                           adrv_0x1ea=None, softHoldActive=0, **{"stock_adopt_pending": False} | cs_kw)
      sent.clear()
      hyundaicanfd.create_ccnc_messages(CP, packer, CAN, frame, SimpleNamespace(enabled=enabled), CS, None,
                                        0, 0, 0, 2, False, 0, 0)
      (name, bus, values), = [m for m in sent if m[0] == "CRUISE_BUTTONS"]
      assert bus == CAN.CAM
      camera.press(values)
      presses.append((frame, values["CRUISE_BUTTONS"]))
    return presses
  return go


def test_automatic_main_press_does_not_leave_the_camera_cruising(run):
  camera = Camera()
  run(camera, 3)
  assert camera.main and camera.acc == 4
  assert not any(b for _, b in run(camera, 60))  # released once: no further presses, no toggling back on


@pytest.mark.parametrize("acc", [1, 2])
@pytest.mark.parametrize("v_ego", [0., 10.])
def test_active_camera_scc_is_released(run, acc, v_ego):
  camera = Camera(True, acc)
  run(camera, 2, v_ego=v_ego)
  assert camera.main and camera.acc == 4


def test_openpilot_engage_activates_it_again_and_never_cancels(run):
  camera = Camera(True, 4)
  presses = run(camera, 20, enabled=True)
  assert camera.acc == 1 and CANCEL not in [b for _, b in presses]


@pytest.mark.parametrize("kw", [{"stock_adopt_pending": True}, {"long": False}, {"hold": True}])
def test_left_alone(run, kw):
  camera = Camera(True, 1)
  run(camera, 10, **kw)
  assert camera.acc == 1


def test_driver_button_is_forwarded_unchanged(run):
  assert {b for _, b in run(Camera(True, 1), 4, button=3)} == {3}
