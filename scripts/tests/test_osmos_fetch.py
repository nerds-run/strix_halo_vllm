import hashlib
import pathlib
import subprocess
import tempfile
import unittest

FETCH = pathlib.Path(__file__).parents[2] / (
    "ansible_collections/nerdsrun/strix_halo_vllm/roles/osmos_service/files/fetch.sh")
BODY = b"weights" * 100


class Fetch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        self.src = self.dir / "src"
        self.src.write_bytes(BODY)
        self.dest = self.dir / "sub/model.gguf"

    def run_fetch(self, size=len(BODY), sha=hashlib.sha256(BODY).hexdigest()):
        return subprocess.run(["bash", str(FETCH), self.src.as_uri(), str(self.dest), str(size), sha],
                              capture_output=True, text=True)

    def test_downloads_then_keeps(self):
        self.assertEqual(self.run_fetch().stdout.strip(), "downloaded")
        self.assertEqual(self.dest.read_bytes(), BODY)
        self.assertEqual(self.run_fetch().stdout.strip(), "present")

    def test_wrong_hash_leaves_nothing_behind(self):
        r = self.run_fetch(sha="0" * 64)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("hash mismatch", r.stderr)
        self.assertEqual(list(self.dest.parent.iterdir()), [])

    def test_refuses_when_the_disk_is_too_small(self):
        r = self.run_fetch(size=10**18)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not enough disk", r.stderr)
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
