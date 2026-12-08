"""奶龙大笑 v10 = v9 with more of the forward bend put into the pelvis (root 60 / trunk 22 instead of
44 / 38, same total) so that the retarget can hold the K1 trunk level left-right (trunk orientation
weight 60) without losing pitch.

v9 = v8 with stronger knee bounce while swinging (5 cm vertical at human scale, ~2.5 cm
on K1) and slower swings (2.8 s each).

v8 = v7 with the head per option B: nod down 15 deg at the forward swing, up 15 deg at
the back swing, no head yaw while swinging, final pose: head level and facing forward.

v7 = v6, but the final gesture is struck DURING the jump (arms start at take-off and
reach the pose at landing), not after landing.

v6 = v5 with: hand tips touching the belly while swinging, final pose with both arms
bent and pointing to the right (right arm up, left arm across the body), head kept facing forward,
final body turned slightly (20 deg) to the right.

v5 = v4 with: hands held higher on the belly and FIXED to the body during the swings
(same arm pose forward and back), larger and symmetric pitch (identical every swing), knees
bouncing up and down while swinging (no hops), and the final move = jump first (hands still on
the belly), land, then strike the pose.

v4 = v3 with much slower swings (2.2 s each), gentler leg shake, and the arms kept clear
of the thighs in the forward bend (retargeted with a 2-3 cm clearance margin).

v3 = v2 + slower swings (1.5 s each), leg shaking (抖腿) during the swings, hands closer
to the belly, and the final pose facing mostly forward (15 deg to the right instead of 45).

v2 description (per the user):

  1. hands held on the belly, the body swings forward / back with a small hop on every
     forward swing, N_SWINGS = 5 times
  2. jump up, turn 45 deg to the right in the air, land in a wide stance with the body slightly
     sideways
  3. hold: right arm raised up toward the right side (上), left arm low (下)

Kept on the 10.5 s timeline of the reference clip (swings 0.30-5.20 s, jump 5.40 s, hold to the end).
Units cm / deg, character frame: faces +Z, left = +X, up = +Y; arm vectors (out, up, fwd) in the trunk frame.

Hop heights are given at ROBOT scale and the flight time follows from ballistics at robot scale
(t_flight = sqrt(8 h / g)); the human trajectory is h / LEG_SCALE because the retarget scales
root and feet heights by LEG_SCALE (0.49). Set HOP_H_ROBOT = 0 for a no-flight version.
"""

import numpy as np

FPS = 30
DURATION = 19.0
LEG_SCALE = 0.49
N_SWINGS = 5
SWING_T0, SWING_T1 = 0.30, 14.30
HOP_H_ROBOT = 0.0            # m, no hops: the legs bounce instead
JUMP_H_ROBOT = 0.06          # m, final jump
JUMP_TAKEOFF = 14.80
FINAL_YAW = -20.0           # deg, final facing (mostly forward, slightly to the right)
SHAKE_HZ, SHAKE_Z, SHAKE_X = 3.0, 5.0, 0.0   # 抖腿: knee bounce frequency, vertical / lateral amplitude (cm, human)
G = 9.81


def flight_time(h):
  return float(np.sqrt(8 * h / G)) if h > 0 else 0.0


ARMS_REST = dict(L_ua=[0.25, -0.97, 0.0], L_fa=[0.18, -0.95, 0.22], R_ua=[0.25, -0.97, 0.0], R_fa=[0.18, -0.95, 0.22])
ARMS_BELLY = dict(L_ua=[0.30, -0.80, 0.52], L_fa=[-0.95, 0.02, 0.30], R_ua=[0.30, -0.80, 0.52], R_fa=[-0.95, 0.02, 0.30])   # hands on the upper belly
# forward swing: hands on the sides of the belly (K1's short arms must not get trapped against the thighs)
ARMS_BELLY_BEND = dict(L_ua=[0.58, -0.72, 0.38], L_fa=[-0.45, -0.30, 0.84], R_ua=[0.58, -0.72, 0.38], R_fa=[-0.45, -0.30, 0.84])
# final: right arm up toward the right side, left arm low in front
ARMS_FINAL = dict(R_ua=[0.78, 0.30, 0.55], R_fa=[0.10, 0.85, 0.52],      # right: up to the right side, elbow bent ~50 deg
                  L_ua=[0.15, -0.35, 0.92], L_fa=[-0.88, 0.15, 0.45])   # left: across the body, forearm pointing right


def pose(hips=(0, 0, 0), root=(0, 0, 0), trunk=(0, 0, 0), head=(0, 0), arms=ARMS_REST):
  d = dict(hips=list(hips), root_yaw=root[0], root_pitch=root[1], root_roll=root[2],
           trunk_twist=trunk[0], trunk_flex=trunk[1], trunk_bend=trunk[2], head_yaw=head[0], head_pitch=head[1])
  d.update({k: list(v) for k, v in arms.items()})
  return d


STAND = pose()
UP = pose(hips=(0, -4, 0), root=(0, 0, 0), trunk=(0, 0, 0), head=(0, 0), arms=ARMS_BELLY)
BEND = pose(hips=(0, -13, -11), root=(0, 60, 0), trunk=(0, 22, 0), head=(0, 15), arms=ARMS_BELLY)
BACK = pose(hips=(0, -9, 8), root=(0, -22, 0), trunk=(0, -38, 0), head=(0, -15), arms=ARMS_BELLY)
ARMS_MID = {k: [0.5 * (x + y) for x, y in zip(ARMS_BELLY[k], ARMS_FINAL[k])] for k in ARMS_FINAL}   # arms rise over the jump
ARMS_AIR = {k: [0.2 * x + 0.8 * y for x, y in zip(ARMS_BELLY[k], ARMS_FINAL[k])] for k in ARMS_FINAL}   # arms mostly up at the apex
CROUCH = pose(hips=(0, -12, 0), root=(-3, 10, 0), trunk=(0, 5, 0), head=(0, 0), arms=ARMS_BELLY)
FINAL = pose(hips=(0, -17, 0), root=(FINAL_YAW, 6, 0), trunk=(0, 2, 0), head=(-FINAL_YAW, 0), arms=ARMS_FINAL)   # head faces forward
LAND = pose(hips=(0, -21, 0), root=(FINAL_YAW, 10, 0), trunk=(0, 4, 0), head=(-FINAL_YAW, 0), arms=ARMS_FINAL)

P = (SWING_T1 - SWING_T0) / N_SWINGS
HOPS = []                        # (takeoff time, flight time, human height cm)
KEYS = [(0.0, STAND), (0.15, pose(hips=(0, -2, 0), arms=ARMS_BELLY))]
for i in range(N_SWINGS):
  ts = SWING_T0 + i * P
  # slow, even swing: up -> forward peak (0.40 P) -> back peak (0.88 P) -> up
  KEYS += [(ts, UP), (ts + 0.25 * P, BEND), (ts + 0.32 * P, BEND), (ts + 0.75 * P, BACK), (ts + 0.82 * P, BACK)]
  if HOP_H_ROBOT > 0:
    HOPS.append((ts + 0.08 * P, flight_time(HOP_H_ROBOT), HOP_H_ROBOT / LEG_SCALE * 100))
T_JF = flight_time(JUMP_H_ROBOT)
T_LAND = JUMP_TAKEOFF + T_JF
KEYS += [(SWING_T1, UP), (JUMP_TAKEOFF - 0.02, CROUCH),
         (JUMP_TAKEOFF + 0.5 * T_JF, pose(hips=(0, -6, 0), root=(0.6 * FINAL_YAW, 4, 0), trunk=(0, 2, 0), head=(-0.6 * FINAL_YAW, 0), arms=ARMS_AIR)),
         (T_LAND + 0.12, LAND), (T_LAND + 0.45, FINAL)]   # gesture struck in the air, held from landing
KEYS += [(T_LAND + 0.45 + 0.6 * i, pose(hips=(0, -18 if i % 2 else -17, 0), root=(FINAL_YAW, 6, 0), trunk=(0, 2, 0), head=(-FINAL_YAW, 0), arms=ARMS_FINAL))
         for i in range(1, int((DURATION - T_LAND - 0.45) / 0.6))] + [(DURATION, FINAL)]
JUMP = (JUMP_TAKEOFF, T_JF, JUMP_H_ROBOT / LEG_SCALE * 100)


def airborne(t):
  """Ballistic vertical offset (cm, human scale) of the whole body; 0 when on the ground."""
  z = np.zeros_like(t)
  for t0, tf, h in HOPS + [JUMP]:
    if tf <= 0:
      continue
    u = (t - t0) / tf
    m = (u > 0) & (u < 1)
    z[m] = 4 * h * u[m] * (1 - u[m])
  return z


def HIPS_EXTRA(t):
  """Flight lift + push-off / landing dip for the small hops (the jump dip is in the keys)."""
  z = airborne(t)
  dip = np.zeros_like(t)
  for t0, tf, h in HOPS:
    dip -= 0.5 * h * (np.exp(-((t - (t0 - 0.06)) / 0.045) ** 2) + np.exp(-((t - (t0 + tf + 0.06)) / 0.045) ** 2))
  # 抖腿: fast knee bounce + alternating lateral sway while swinging (off during flight)
  on = _smooth(0.0, 1.0, t, SWING_T0, SWING_T0 + 0.3) - _smooth(0.0, 1.0, t, SWING_T1 - 0.2, SWING_T1 + 0.1)
  on = on * (z <= 0)
  ph = 2 * np.pi * SHAKE_HZ * t
  shake_z = -SHAKE_Z * 0.5 * (1 - np.cos(ph)) * on
  shake_x = SHAKE_X * np.sin(0.5 * ph) * on
  return np.stack([shake_x, z + dip + shake_z, np.zeros_like(t)], 1)


def _smooth(a, b, t, t0, t1):
  s = np.clip((t - t0) / (t1 - t0), 0, 1)
  s = s * s * (3 - 2 * s)
  return a + (b - a) * s


def FEET(t):
  yaw_f = np.radians(FINAL_YAW)
  lat_f = np.array([np.cos(yaw_f), -np.sin(yaw_f)])
  z = airborne(t)
  out = {}
  for side, sgn in (("Right", -1), ("Left", 1)):
    start, end = np.array([sgn * 10.0, 0.0]), sgn * 34.0 * lat_f
    t0, t1 = JUMP_TAKEOFF + 0.1 * T_JF, T_LAND - 0.05 * T_JF
    xz = np.stack([_smooth(start[0], end[0], t, t0, t1), _smooth(start[1], end[1], t, t0, t1)], 1)
    yaw = _smooth(sgn * 8.0, FINAL_YAW + sgn * 25.0, t, t0, t1)
    out[side] = (xz, z.copy(), yaw)
  return out
