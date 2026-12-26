import importlib.util
import json
import pathlib
import sqlite3
import unittest

PATH = pathlib.Path(__file__).parents[2] / (
    "ansible_collections/nerdsrun/strix_halo_vllm/roles/osmos_service/files/webui_sync.py")
spec = importlib.util.spec_from_file_location("webui_sync", PATH)
ws = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ws)

WANT = {"url": "http://h:8080/v1", "key": "k", "models": [{"pack": "a", "title": "A"}]}


def make_db(users=1, urls=None, keys=None):
    db = sqlite3.connect(":memory:")
    db.executescript(
        "create table config(key text primary key,value json,updated_at bigint);"
        "create table user(id text,role text,created_at int);"
        "create table model(id text primary key,user_id text,base_model_id text,name text,meta text,"
        "params text,created_at int,updated_at int,is_active boolean);"
        "create table function(id text primary key,user_id text,name text,type text,content text,meta text,"
        "created_at int,updated_at int,valves text,is_active int,is_global int,version_id text);")
    if users:
        db.execute("insert into user values('u1','admin',1)")
    for k, v in (("openai.api_base_urls", urls), ("openai.api_keys", keys)):
        if v is not None:
            db.execute("insert into config values(?,?,0)", (k, json.dumps(v)))
    return db


def conf(db, key):
    return json.loads(db.execute("select value from config where key=?", (key,)).fetchone()[0])


class Sync(unittest.TestCase):
    def test_keeps_other_connections_and_their_keys(self):
        db = make_db(urls=["http://h:8080/v1", "http://h:13305/v1"], keys=["old", "lemon"])
        self.assertTrue(ws.sync(db, WANT))
        self.assertEqual(conf(db, "openai.api_base_urls"), ["http://h:8080/v1", "http://h:13305/v1"])
        self.assertEqual(conf(db, "openai.api_keys"), ["k", "lemon"])

    def test_second_run_changes_nothing(self):
        db = make_db()
        self.assertTrue(ws.sync(db, WANT))
        self.assertFalse(ws.sync(db, WANT))

    def test_missing_keys_are_padded_not_shifted(self):
        self.assertEqual(ws.connections(["a", "b"], ["x"], "c", "k"), (["a", "b", "c"], ["x", "", "k"]))

    def test_existing_model_keeps_its_settings(self):
        db = make_db()
        meta = {"description": "mine", "capabilities": {"vision": False, "usage": False}}
        db.execute("insert into model values('osmos-a','u1',null,'My name',?,'{}',0,0,1)", (json.dumps(meta),))
        ws.sync(db, WANT)
        name, got = db.execute("select name,meta from model").fetchone()
        self.assertEqual(name, "My name")
        self.assertEqual(json.loads(got), {"description": "mine", "capabilities": {"vision": False, "usage": True}})

    def test_effort_is_set_once_without_a_restart(self):
        db = make_db()
        ws.sync(db, WANT)
        low = {**WANT, "models": [{**WANT["models"][0], "reasoning_effort": "low"}]}
        self.assertEqual(ws.sync(db, low), "changed")
        self.assertEqual(json.loads(db.execute("select params from model").fetchone()[0]), {"reasoning_effort": "low"})
        self.assertEqual(ws.sync(db, low), "")

    def test_effort_chosen_in_the_ui_is_kept(self):
        self.assertEqual(ws.with_effort({"reasoning_effort": "max", "seed": 1}, "low"),
                         {"reasoning_effort": "max", "seed": 1})

    def test_role_replaces_only_its_own_effort(self):
        db = make_db()
        for effort, want in (("low", {"reasoning_effort": "low"}),
                             (20, {"custom_params": {"chat_template_kwargs": '{"reasoning_effort": 20}'}}),
                             ("low", {"reasoning_effort": "low"})):
            conf = {**WANT, "models": [{**WANT["models"][0], "reasoning_effort": effort}]}
            ws.sync(db, conf)
            self.assertEqual(json.loads(db.execute("select params from model").fetchone()[0]), want)
            self.assertEqual(ws.sync(db, conf), "")

    def test_number_keeps_other_template_kwargs(self):
        got = ws.with_effort({"custom_params": {"chat_template_kwargs": '{"a": 1}', "b": "2"}}, 20)
        self.assertEqual(got["custom_params"]["b"], "2")
        self.assertEqual(ws.template_kwargs(got), {"a": 1, "reasoning_effort": 20})

    def test_only_the_listed_tools_stay_on(self):
        db = make_db()
        ws.sync(db, WANT)
        self.assertEqual(ws.sync(db, {**WANT, "tools": ["time"]}), "restart")
        got = json.loads(db.execute("select meta from model").fetchone()[0])["builtinTools"]
        self.assertEqual([k for k, on in got.items() if on], ["time"])
        self.assertIs(got["todos"], False)
        self.assertEqual(ws.sync(db, {**WANT, "tools": ["time"]}), "")
        self.assertEqual(ws.sync(db, {**WANT, "tools": ["time", "files"]}), "restart")

    def test_tools_and_effort_change_together(self):
        db = make_db()
        ws.sync(db, WANT)
        both = {**WANT, "tools": [], "models": [{**WANT["models"][0], "reasoning_effort": "low"}]}
        self.assertEqual(ws.sync(db, both), "restart")
        meta = json.loads(db.execute("select meta from model").fetchone()[0])
        self.assertEqual((meta["osmos_effort"], meta["builtinTools"]["todos"]), ("low", False))
        self.assertEqual(ws.sync(db, both), "")

    def test_tools_chosen_in_the_ui_are_kept(self):
        mine = {"builtinTools": {"todos": True}, "osmos_tools": {"todos": False}}
        self.assertEqual(ws.with_tools(mine, ["time"]), mine)
        self.assertEqual(ws.with_tools({}, None), {})

    def test_misspelt_tool_is_refused(self):
        with self.assertRaises(ValueError):
            ws.with_tools({}, ["websearch"])

    def test_token_line_is_installed_updated_and_removed(self):
        db = make_db()
        ws.sync(db, WANT)
        self.assertEqual(ws.sync(db, {**WANT, "token_line": "v1"}), "changed")
        self.assertEqual(ws.sync(db, {**WANT, "token_line": "v1"}), "")
        db.execute("update function set is_active=0")  # switched off in the UI
        self.assertEqual(ws.sync(db, {**WANT, "token_line": "v2"}), "changed")
        self.assertEqual(db.execute("select content,is_active,is_global from function").fetchall(), [("v2", 0, 1)])
        self.assertEqual(ws.sync(db, {**WANT, "token_line": None}), "changed")
        self.assertEqual(ws.sync(db, {**WANT, "token_line": None}), "")
        self.assertEqual(db.execute("select count(*) from function").fetchone()[0], 0)

    def test_no_account_yet_adds_no_model(self):
        db = make_db(users=0)
        ws.sync(db, WANT)
        self.assertEqual(db.execute("select count(*) from model").fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
