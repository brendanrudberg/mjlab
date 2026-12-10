"""Keyboard teleop for a running `play --teleop-port PORT` (e.g. with the viser
viewer, which has no keyboard input). Run it in a terminal on the machine
running play, e.g. over SSH from a laptop:

  uv run src/mjlab/scripts/teleop_keys.py [--port 8765]

Keys (as in the native viewer): Up/W faster, Down/S slower (negative =
backward), X stop, J jump, [ / ] jump height, M back to sampled commands,
Q quit. Standard library only.
"""

import argparse
import curses
import socket

# GLFW key codes, as in mjlab.viewer.native.keys.
UP, DOWN, W, S, X, M, J, LB, RB = 265, 264, 87, 83, 88, 77, 74, 91, 93
CURSES_TO_GLFW = {
  curses.KEY_UP: UP,
  curses.KEY_DOWN: DOWN,
  ord("w"): W,
  ord("W"): W,
  ord("s"): S,
  ord("S"): S,
  ord("x"): X,
  ord("X"): X,
  ord("m"): M,
  ord("M"): M,
  ord("j"): J,
  ord("J"): J,
  ord("["): LB,
  ord("]"): RB,
}
HELP = "Up/W faster  Down/S slower  X stop  J jump  [ ] height  M sampled  Q quit"


def run(screen, port: int) -> None:
  curses.curs_set(0)
  sock = socket.create_connection(("127.0.0.1", port))
  reply = sock.makefile("r")
  screen.addstr(0, 0, HELP)
  screen.addstr(2, 0, f"connected to play on 127.0.0.1:{port}")
  history: list[str] = []
  while True:
    ch = screen.getch()
    if ch in (ord("q"), ord("Q")):
      return
    code = CURSES_TO_GLFW.get(ch)
    if code is None:
      continue
    sock.sendall(f"{code}\n".encode())
    msg = reply.readline().strip()
    if msg:
      history = (history + [msg])[-10:]
      for i, line in enumerate(reversed(history)):
        screen.move(4 + i, 0)
        screen.clrtoeol()
        screen.addstr(4 + i, 0, ("> " if i == 0 else "  ") + line)
    screen.refresh()


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--port", type=int, default=8765)
  curses.wrapper(run, parser.parse_args().port)


if __name__ == "__main__":
  main()
