"""Progress reporting and cancellation for long-running calls."""


class Cancelled(RuntimeError):
    """Raised when a long call is stopped through its `cancel` argument."""


def print_progress(ev):
    print(f"[{ev['label']}] {ev['done']}/{ev['total']}", flush=True)


class Progress:
    """progress: callback(dict) after each step; cancel: threading.Event or () -> bool."""

    def __init__(self, label, total, progress=None, cancel=None):
        self.label, self.total, self.done = label, total, 0
        self.progress, self.cancel = progress, cancel

    def check(self):
        if self.cancel is None:
            return
        stop = self.cancel.is_set() if hasattr(self.cancel, "is_set") else self.cancel()
        if stop:
            raise Cancelled(f"{self.label} cancelled after {self.done}/{self.total}")

    def step(self, n=1, **info):
        self.done += n
        if self.progress is not None:
            self.progress({"label": self.label, "done": self.done, "total": self.total, **info})
        self.check()