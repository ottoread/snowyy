import os

from powder import envfile


def test_env_file_loads_without_overriding(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text('# comment\nexport POWDER_TEST_A="one"\nPOWDER_TEST_B=two\n\nbad line\n')
    monkeypatch.delenv("POWDER_TEST_A", raising=False)
    monkeypatch.setenv("POWDER_TEST_B", "already")
    envfile.load(f)
    assert os.environ["POWDER_TEST_A"] == "one"
    assert os.environ["POWDER_TEST_B"] == "already"


def test_missing_env_file_is_fine(tmp_path):
    envfile.load(tmp_path / "nope")
