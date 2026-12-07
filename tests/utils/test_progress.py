import threading

import pytest

from neurolens.core.runtime import Harness
from neurolens.methods.tuned_lens import train_tuned_lens
from neurolens.utils.progress import Cancelled, Progress


def test_progress_reports_each_step():
    events = []
    p = Progress("job", 3, progress=events.append)
    for i in range(3):
        p.step(item=i)
    assert [e["done"] for e in events] == [1, 2, 3]
    assert events[-1] == {"label": "job", "done": 3, "total": 3, "item": 2}


def test_event_cancels_after_reporting():
    stop, events = threading.Event(), []
    p = Progress("job", 5, progress=events.append, cancel=stop)
    p.step()
    stop.set()
    with pytest.raises(Cancelled, match="1/5|2/5"):
        p.step()
    assert len(events) == 2                         # the last step was still reported


def test_callable_cancel_and_precheck():
    with pytest.raises(Cancelled):
        Progress("job", 1, cancel=lambda: True).check()


def test_cancel_stops_a_real_fit(lm):
    tok, model = lm
    h = Harness(model, tok)
    stop, seen = threading.Event(), []

    def on_step(ev):
        seen.append(ev)
        stop.set()                                  # cancel right after the first prompt

    with pytest.raises(Cancelled):
        train_tuned_lens(h, ["A short sentence.", "Another one here.", "And a third."],
                         layers=[1], epochs=1, progress=on_step, cancel=stop)
    assert len(seen) == 1 and seen[0]["total"] == 3