"""The three-step root resolution: environment variable, local path, bundle fallback."""
import os
import unittest

import data_paths


class TestRootResolution(unittest.TestCase):
    """_root() decides where every data path hangs off, so each branch is checked here."""

    ENV = "TOXFILTER_TEST_ROOT"
    LOCAL_PRESENT = "/stor/home/dhc837/ToxFilter_data"
    LOCAL_ABSENT = "/nonexistent/ToxFilter_data"

    def tearDown(self):
        os.environ.pop(self.ENV, None)

    def test_env_var_wins_even_when_local_exists(self):
        os.environ[self.ENV] = "/explicit"
        self.assertEqual(
            str(data_paths._root(self.ENV, self.LOCAL_PRESENT, "ToxFilter_data")),
            "/explicit")

    def test_local_path_used_when_it_exists(self):
        if not os.path.exists(self.LOCAL_PRESENT):
            self.skipTest(f"{self.LOCAL_PRESENT} is absent on this host")
        self.assertEqual(
            str(data_paths._root(self.ENV, self.LOCAL_PRESENT, "ToxFilter_data")),
            self.LOCAL_PRESENT)

    def test_bundle_used_when_local_is_absent(self):
        """A clone with ToxSynFilter_large_data/ unpacked beside it needs no configuration."""
        self.assertEqual(
            data_paths._root(self.ENV, self.LOCAL_ABSENT, "ToxFilter_data"),
            data_paths.EXTERNAL_DATA / "ToxFilter_data")

    def test_strict_bundle_ignores_an_existing_local_path(self):
        """A rehearsal must not be satisfied by the data already on the building machine."""
        was = data_paths.STRICT_BUNDLE
        data_paths.STRICT_BUNDLE = True
        try:
            self.assertEqual(
                data_paths._root(self.ENV, self.LOCAL_PRESENT, "ToxFilter_data"),
                data_paths.EXTERNAL_DATA / "ToxFilter_data")
        finally:
            data_paths.STRICT_BUNDLE = was


if __name__ == "__main__":
    unittest.main()
