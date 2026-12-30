"""Linux process ownership for a socket-activated CosyVoice sidecar."""
import os
from pathlib import Path
import select
import threading


def activation_fd():
    if os.getenv("LISTEN_PID") != str(os.getpid()):
        return None
    if os.getenv("LISTEN_FDS") != "1":
        raise RuntimeError("expected exactly one CosyVoice listening socket")
    return 3


def watch_owner(cgroup, stop):
    """Follow this instance of the GPU worker, even when its path is reused."""
    events = (Path(cgroup) / "cgroup.events").open("rb", buffering=0)

    def populated():
        events.seek(0)
        return b"populated 1" in events.read().splitlines()

    # Register before reading so the owner's last exit cannot race the check.
    try:
        poller = select.poll()
        poller.register(events, select.POLLPRI)
        if not populated():
            raise RuntimeError("CosyVoice GPU worker group is empty")
    except Exception:
        events.close()
        raise

    def wait():
        with events:
            try:
                while True:
                    poller.poll()
                    if not populated():
                        break
            except OSError:
                # A deleted cgroup also ends this allocation.
                pass
        stop()

    threading.Thread(target=wait, name="cosyvoice-owner", daemon=True).start()
