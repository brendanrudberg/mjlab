"""Hold-to-accelerate keyboard teleop for `play --teleop-port PORT`, run on
your laptop. While D (or Right, Up, W) is held the speed command accelerates
forward at 1 m/s^2, A (or Left, Down, S) backward at 1 m/s^2; with neither
held it returns to 0 at 0.5 m/s^2 (the ramp runs in play). Space or J jump,
[ / ] jump height, X stop, M sampled commands, Esc quit. While the viewer's
Twist > Enable is on, its sliders drive and these keys are ignored.

Needs Python 3 and pynput (`pip install pynput`) on the laptop; on macOS give
your terminal Input Monitoring permission. pynput listens to the whole
keyboard, not just this window, so keys typed elsewhere also count while it
runs. Forward the port first:

  ssh -L 8765:localhost:8765 <user>@<lab machine>
  python teleop_hold.py [--port 8765]
"""

import argparse
import socket
import threading

from pynput import keyboard  # ty: ignore[unresolved-import]  (laptop-only dependency)

# GLFW key codes, as in mjlab.viewer.native.keys.
FWD, BACK, JUMP = 265, 264, 74
SPECIAL = {
  keyboard.Key.up: FWD,
  keyboard.Key.right: FWD,
  keyboard.Key.down: BACK,
  keyboard.Key.left: BACK,
  keyboard.Key.space: JUMP,
}
CHARS = {
  "d": FWD,
  "w": FWD,
  "a": BACK,
  "s": BACK,
  "x": 88,
  "m": 77,
  "j": JUMP,
  "[": 91,
  "]": 93,
}


def code_of(key) -> int | None:
  if key in SPECIAL:
    return SPECIAL[key]
  char = getattr(key, "char", None)
  return CHARS.get(char.lower()) if char else None


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--host", default="127.0.0.1")
  parser.add_argument("--port", type=int, default=8765)
  args = parser.parse_args()
  sock = socket.create_connection((args.host, args.port))
  held: dict[object, int] = {}  # physical key -> code, while down
  lock = threading.Lock()

  def send(msg: str) -> None:
    with lock:
      sock.sendall(f"{msg}\n".encode())

  def replies() -> None:
    for line in sock.makefile("r"):
      if line.strip():
        print(line.strip(), flush=True)

  def on_press(key):
    if key == keyboard.Key.esc:
      return False
    code = code_of(key)
    if code is None or key in held:  # unbound, or auto-repeat
      return None
    first = code not in held.values()
    held[key] = code
    if first:
      send(f"down {code}")
    return None

  def on_release(key):
    code = held.pop(key, None)
    if code is not None and code not in held.values():
      send(f"up {code}")

  threading.Thread(target=replies, daemon=True).start()
  print(
    "hold D / A (or arrows) to speed up forward / backward; Space jump,"
    " [ ] jump height, X stop, M sampled commands, Esc quit"
  )
  with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
    listener.join()


if __name__ == "__main__":
  main()
