"""The docs have to match the repo: every role default, digest and task."""

import hashlib
import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).parents[2]
COLL = ROOT / "ansible_collections/nerdsrun/strix_halo_vllm"
VARS = (COLL / "docs/VARIABLES.md").read_text()
ROWS = {m[1]: m[2] for m in re.finditer(r"^\| `(\w+)` \| [^|]* \| (.*?) \|", VARS, re.M)}


def defaults():
    for f in sorted(COLL.glob("roles/*/defaults/main.yml")):
        for m in re.finditer(r"^([a-z]\w*):[ \t]*(.*(?:\n[ \t]+.*)*)", f.read_text(), re.M):
            yield f.parts[-3], m[1], re.sub(r"\s+#.*", "", m[2]).strip("\"'")


class Docs(unittest.TestCase):
    def test_every_role_default_is_documented(self):
        self.assertEqual([f"{r}: {k}" for r, k, _ in defaults() if k not in ROWS], [])

    def test_simple_defaults_match(self):
        wrong = []
        for role, name, value in defaults():
            doc = re.sub(r"[`\"]", "", ROWS.get(name, ""))
            if re.fullmatch(r"\d+|true|false", value) and re.fullmatch(r"\d+|true|false", doc) and doc != value:
                wrong.append(f"{role}: {name} is {value}, documented as {doc}")
        self.assertEqual(wrong, [])

    def test_documented_digests_are_current(self):
        real = {k: v for _, k, v in defaults()}
        stale = [k for k, doc in ROWS.items() for d in re.findall(r"sha256:([0-9a-f]{8})", doc)
                 if "sha256:" + d not in real.get(k, "")]
        self.assertEqual(stale, [])

    def test_documented_tasks_exist(self):
        tasks = set(re.findall(r'^\[tasks\."?([\w:.-]+?)"?\]', (ROOT / "mise.toml").read_text(), re.M))
        used = {}
        for f in [ROOT / "README.md", *COLL.glob("docs/*.md")]:
            for t in re.findall(r"mise run ([a-z][\w-]*(?::[\w-]+)*)(?![\w:*-])", f.read_text()):
                used.setdefault(t, f.name)
        self.assertEqual({t: f for t, f in used.items() if t not in tasks}, {})

    def test_engine_build_and_image_tag_change_together(self):
        """An existing tag is never rebuilt, so an edited build under the old tag would not arrive."""
        role = COLL / "roles/osmos_service"
        tag = re.search(r'^osmos_image: ".*-(r\d+)"', (role / "defaults/main.yml").read_text(), re.M)[1]
        build = b"".join((role / "files" / name).read_bytes() for name in ("Containerfile", "nap.patch"))
        self.assertEqual((tag, hashlib.sha256(build).hexdigest()), ("r1", "561e0977f1dcecac858578f3f00c7fffecd0140add0df5002eec346183081763"))

    def test_osmos_models_and_default_are_documented(self):
        """Each model needs its switch task and README rows, and one default is named everywhere."""
        text = (COLL / "roles/osmos_service/defaults/main.yml").read_text()
        default = re.search(r"^osmos_profile: (\w+)", text, re.M)[1]
        body = re.search(r"^osmos_profiles:\n(.*?)^\S", text, re.M | re.S)[1]
        packs = dict(re.findall(r"^  (\w+):\n    title: .*\n    pack: (\S+)", body, re.M))
        self.assertEqual(sorted(packs), sorted(re.findall(r"^  (\w+):$", body, re.M)))
        readme, mise = (ROOT / "README.md").read_text(), (ROOT / "mise.toml").read_text()
        rows = dict(re.findall(r"^\| `(\w+)`( \(default\))? \|.*`mise run model:\w+` \|$", readme, re.M))
        self.assertEqual({p: bool(d) for p, d in rows.items()}, {p: p == default for p in packs})
        for profile, pack in packs.items():
            self.assertRegex(mise, rf'\[tasks\."model:\w+"\]\n.*\n.* -e model_target={profile}"')
            self.assertIn(f'"modelID": "osmos-{pack}"', readme)
        self.assertEqual(ROWS["osmos_profile"], f"`{default}`")
        self.assertIn(f"model_target: {default}\n", (COLL / "playbooks/model_switch.yml").read_text())
        title = re.search(rf"^  {default}:\n    title: \"(.*)\"", body, re.M)[1]
        self.assertIn(f"{title} (default)", re.search(r'tasks."deploy:osmos".*\n(.*)', mise)[1])

    def test_playbook_vars_do_not_refer_to_themselves(self):
        """foo: "{{ foo | default(x) }}" is a template loop, fatal at the first use."""
        bad = [f"{f.name}: {m[1]}" for f in COLL.glob("playbooks/**/*.yml")
               for m in re.finditer(r"^ {4}(\w+): .*\{\{[^}]*(?<![\w.])\1(?!\w)", f.read_text(), re.M)]
        self.assertEqual(bad, [])

    def test_health_checks_avoid_localhost(self):
        """localhost is ::1 first on Fedora, and the containers listen on IPv4."""
        bad = [f"{f.parts[-3]}/{f.name}" for f in COLL.glob("roles/*/tasks/*.yml")
               if re.search(r"^\s*url: .*//localhost", f.read_text(), re.M)]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
