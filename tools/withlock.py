"""Counting semaphore for heavy commands, so parallel workers don't exhaust RAM.

usage: python3 tools/withlock.py NAME SLOTS -- command args...
Slots are flock()ed files, so a killed process always frees its slot.
"""
import fcntl, os, subprocess, sys, tempfile, time

name, slots = sys.argv[1], int(sys.argv[2])
cmd = sys.argv[sys.argv.index("--") + 1 :]
root = os.path.join(tempfile.gettempdir(), "hodl-locks")
os.makedirs(root, exist_ok=True)
while True:
    for i in range(slots):
        handle = open(os.path.join(root, f"{name}.{i}"), "w")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            continue
        sys.exit(subprocess.run(cmd).returncode)
    time.sleep(0.3)
