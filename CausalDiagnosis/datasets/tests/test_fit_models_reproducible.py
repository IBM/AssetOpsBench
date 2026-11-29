"""The models file of the diagnostics server is a function of its data file and its code alone, so a models file fitted on
another day, node or run compares equal as a whole file, for the comparison of a task's fit with the fit of its tree on the
cluster and for the hash of the fitted models in the run ledger, without a mask on any key."""
import datetime
import os

REAL_DATE = datetime.date  # taken at import, before a test replaces datetime.date


class Calendar(REAL_DATE):
    """datetime.date whose today() answers the day that a test sets on the class."""

    day = None

    @classmethod
    def today(cls):
        return cls.fromisoformat(cls.day)


def test_the_models_file_has_the_same_bytes_whichever_day_it_is_fitted(tiny, tiny_recordings, tmp_path, monkeypatch):
    """The tiny recordings fitted and written on two different days by write_models, the writer of the models file, give
    two files of the same bytes."""
    from CausalDiagnosis.mcp_servers.Causal_Diagnosis_MCP.offline.fit_models import write_models

    monkeypatch.setenv(tiny.records["data_env"], str(tiny_recordings))  # the data file of the asset, found through its variable as the fit finds it
    monkeypatch.setattr(datetime, "date", Calendar)  # the date source of every module that reads it through the datetime module
    days = ("2026-01-01", "2026-01-02")
    written = []
    for day in days:
        Calendar.day = day
        path = tmp_path / f"models_{day}.json"
        write_models(path, asset_id=tiny.asset_id)
        written.append(path.read_bytes())
    first, second = written
    at = len(os.path.commonprefix(written))
    window = slice(max(at - 24, 0), at + 16)
    assert first == second, (f"the models file fitted on {days[0]} differs from the one fitted on {days[1]} from byte {at}: "
                             f"{first[window]!r} against {second[window]!r}")
