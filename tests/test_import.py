import scenematch


def test_import_exposes_version() -> None:
    assert isinstance(scenematch.__version__, str)
