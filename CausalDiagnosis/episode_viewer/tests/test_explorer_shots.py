"""The helper of the explorer's screenshots that opens a view (explorer/shots.py, the inner function opened of main): handed a
stub page that records every call it receives, it goes to the given address, then waits for the given selector, then waits the
given time, in that order, with those arguments and with no other call. The helper needs no browser, so the test reads it from
the code of main and runs it on the stub."""
import types

from CausalDiagnosis.episode_viewer.explorer import shots


class RecordingPage:
    """A stand-in for a browser page that records the name and the arguments of every call it receives."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *args, **kwargs: self.calls.append((name, args, kwargs))


def _opened():
    """The inner helper opened of main, built from its code with the module's globals, since it reads no variable of main."""
    (code,) = [c for c in shots.main.__code__.co_consts if isinstance(c, types.CodeType) and c.co_name == "opened"]
    assert not code.co_freevars, code.co_freevars
    return types.FunctionType(code, vars(shots))


def test_the_helper_goes_to_the_address_then_waits_for_the_selector_then_waits_the_given_time():
    opened = _opened()
    for address, selector, wait_ms in (("http://made-up.invalid/a/#/view", "#made-up-node", 1), ("about:blank", ".other", 750)):
        pg = RecordingPage()
        opened(pg, address, selector, wait_ms)
        assert pg.calls == [("goto", (address,), {}), ("wait_for_selector", (selector,), {}), ("wait_for_timeout", (wait_ms,), {})]
