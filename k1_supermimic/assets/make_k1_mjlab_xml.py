"""Build an mjlab-compatible Booster K1 MJCF from the official booster_assets model.

Input : booster_assets/robots/K1/K1_22dof.xml (official, 22 DoF)
Output: k1_22dof_mjlab.xml  (place next to the official meshes/ folder or copy them)

Edits (kinematics, inertias and joint ranges are untouched):
  * drop <option> and the global <default> (solref 0.001 is below 2*timestep at
    mjlab's 5 ms step; MuJoCo would clamp it anyway) -> mjlab sim settings rule
  * drop skybox / ground plane / lights (mjlab adds its own terrain)
  * drop <actuator> (mjlab adds BuiltinPositionActuators from the robot cfg)
  * name every geom: visual ones "<body>_visual<k>", collision ones
    "<body>_collision<k>", feet boxes "left_foot_collision" / "right_foot_collision"
    (mjlab's CollisionCfg / foot-friction DR select geoms by regex on names)
  * IMU sensors with mjlab's names on the existing "imu" site:
    imu_ang_vel (gyro), imu_lin_vel (velocimeter), imu_lin_acc, imu_upvector
  * <contact><exclude> for every body pair two joints apart (links sharing a joint
    housing, e.g. trunk / hip-roll): their collision geoms overlap inside the joint
    when self-collision is enabled (MuJoCo itself only skips parent/child)

Usage: python -I make_k1_mjlab_xml.py <K1_22dof.xml> <out.xml>
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET

FOOT_BODIES = {"left_ankle_roll_link": "left_foot_collision", "right_ankle_roll_link": "right_foot_collision"}


def main(src: str, dst: str) -> None:
  tree = ET.parse(src)
  root = tree.getroot()
  root.set("model", "booster_k1")

  for tag in ("option", "default", "actuator", "sensor"):
    for el in root.findall(tag):
      root.remove(el)

  asset = root.find("asset")
  for el in list(asset):
    if el.tag in ("texture", "material"):
      asset.remove(el)

  wb = root.find("worldbody")
  for el in list(wb):
    if el.tag in ("light", "geom", "camera"):
      wb.remove(el)

  n_col = n_vis = 0
  for body in wb.iter("body"):
    bname = body.get("name")
    k_col = k_vis = 0
    for g in body.findall("geom"):
      g.attrib.pop("name", None)
      visual = g.get("contype") == "0" and g.get("conaffinity") == "0"
      if visual:
        g.set("name", f"{bname}_visual{k_vis}")
        k_vis += 1
        n_vis += 1
        continue
      if bname in FOOT_BODIES and g.get("type") == "box":
        g.set("name", FOOT_BODIES[bname])
      else:
        g.set("name", f"{bname}_collision{k_col}")
        k_col += 1
      if g.get("rgba", "").endswith(" 0.0"):
        g.set("rgba", g.get("rgba")[:-3] + "0.3")  # make hidden collision boxes visible
      n_col += 1

  # bodies two joints apart -> exclude (joint housings)
  parent = {}
  for body in wb.iter("body"):
    for child in body.findall("body"):
      parent[child.get("name")] = body.get("name")
  def chain(n):
    out = [n]
    while out[-1] in parent:
      out.append(parent[out[-1]])
    return out
  names = [b.get("name") for b in wb.iter("body") if b.findall("geom")]
  contact = ET.SubElement(root, "contact")
  n_ex = 0
  for i, a in enumerate(names):
    for b in names[i + 1:]:
      ca, cb = chain(a), chain(b)
      common = next(c for c in ca if c in cb)
      if ca.index(common) + cb.index(common) == 2:
        ET.SubElement(contact, "exclude", body1=a, body2=b)
        n_ex += 1

  sensor = ET.SubElement(root, "sensor")
  ET.SubElement(sensor, "gyro", name="imu_ang_vel", site="imu")
  ET.SubElement(sensor, "velocimeter", name="imu_lin_vel", site="imu")
  ET.SubElement(sensor, "accelerometer", name="imu_lin_acc", site="imu")
  ET.SubElement(sensor, "framezaxis", name="imu_upvector", objtype="body", objname="world", reftype="site", refname="imu")

  ET.indent(tree, space="  ")
  tree.write(dst, encoding="unicode")
  print(f"wrote {dst}: {n_col} collision geoms, {n_vis} visual geoms, {n_ex} joint-housing excludes")


if __name__ == "__main__":
  main(sys.argv[1], sys.argv[2])
