"""Point Open WebUI at the osmos models. Runs inside its container; settings on stdin.

Open WebUI keeps connections in its database, which wins over its environment,
so a new API key or model never arrives by redeploying the container.
Prints "restart", "changed" (Open WebUI reads model params and functions on every
message, so no restart) or "ok".
"""

import json
import sqlite3
import sys
import time

DB = "/app/backend/data/webui.db"

# Open WebUI's built-in tool categories (v0.14.3, get_builtin_tools). One that is
# not listed as false in a model's settings is on, so all have to be named.
TOOLS = (
    "artifacts", "automations", "calendar", "canvas", "channels", "chats", "code_interpreter", "files",
    "image_generation", "knowledge", "memory", "models", "notes", "notifications", "skills", "subagents",
    "tasks", "time", "todos", "tools", "user_input", "users", "video_generation", "visualizations", "web_search",
)


def connections(urls, keys, url, key):
    """The two parallel lists with url present exactly once, carrying key."""
    keys = (keys + [""] * len(urls))[: len(urls)]
    pairs = [(u, k) for u, k in zip(urls, keys)]
    if url in urls:
        return urls, [key if u == url else k for u, k in pairs]
    return urls + [url], keys + [key]


def with_usage(meta):
    """Model settings with the token counts switched on."""
    meta = dict(meta or {})
    meta["capabilities"] = {**(meta.get("capabilities") or {}), "usage": True}
    return meta


def with_tools(meta, keep):
    """Model settings with only the built-in tools in keep; keep=None leaves them alone.

    A selection other than the one this script wrote last was made by hand and stays.
    """
    unknown = set(keep or ()) - set(TOOLS)
    if unknown:
        raise ValueError("unknown Open WebUI tools: " + ", ".join(sorted(unknown)))
    now = meta.get("builtinTools")
    if keep is None or (now and now != meta.get("osmos_tools")):
        return meta
    want = {name: name in keep for name in TOOLS}
    return {**meta, "builtinTools": want, "osmos_tools": want}


def template_kwargs(params):
    """The model's chat_template_kwargs; Open WebUI stores custom params as JSON text."""
    value = (params.get("custom_params") or {}).get("chat_template_kwargs") or {}
    return json.loads(value) if isinstance(value, str) else value


def effort_of(params):
    return params.get("reasoning_effort") or template_kwargs(params).get("reasoning_effort")


def with_effort(params, effort, last=None):
    """Model params with a default reasoning effort.

    An effort other than the one this script wrote last was chosen by hand and
    stays. A number goes in as a template kwarg, because Open WebUI turns
    reasoning_effort itself into text and the engine refuses "20".
    """
    params = json.loads(json.dumps(params or {}))
    now = effort_of(params)
    if not effort or (now and now != last):
        return params
    params.pop("reasoning_effort", None)
    custom = params.pop("custom_params", None) or {}
    kwargs = {k: v for k, v in template_kwargs({"custom_params": custom}).items() if k != "reasoning_effort"}
    if isinstance(effort, int):
        kwargs["reasoning_effort"] = effort
    else:
        params["reasoning_effort"] = effort
    custom = {k: v for k, v in custom.items() if k != "chat_template_kwargs"}
    if kwargs:
        custom["chat_template_kwargs"] = json.dumps(kwargs)
    if custom:
        params["custom_params"] = custom
    return params


def sync_token_line(db, code, admin, now):
    """Install, update or (code=None) remove the token line. Switched off in the UI, it stays off."""
    row = db.execute("select content from function where id='osmos_token_line'").fetchone()
    if row and not code:
        db.execute("delete from function where id='osmos_token_line'")
    elif row and row[0] != code:
        db.execute("update function set content=?, updated_at=? where id='osmos_token_line'", (code, now))
    elif code and not row and admin:
        db.execute(
            "insert into function(id,user_id,name,type,content,meta,created_at,updated_at,is_active,is_global) "
            "values('osmos_token_line',?,'Token line','filter',?,?,?,?,1,1)",
            (admin[0], code, json.dumps({"description": "Tokens, speed and context use on every reply"}), now, now),
        )
    else:
        return False
    return True


def sync(db, want):
    changed = params_changed = False
    now = int(time.time())

    def get(name, default):
        row = db.execute("select value from config where key=?", (name,)).fetchone()
        return json.loads(row[0]) if row else default

    def put(name, value):
        db.execute(
            "insert into config(key,value,updated_at) values(?,?,?) "
            "on conflict(key) do update set value=excluded.value, updated_at=excluded.updated_at",
            (name, json.dumps(value), now),
        )

    urls, keys = get("openai.api_base_urls", []), get("openai.api_keys", [])
    new = connections(urls, keys, want["url"], want["key"])
    if new != (urls, keys):
        put("openai.api_base_urls", new[0])
        put("openai.api_keys", new[1])
        changed = True

    admin = db.execute("select id from user where role='admin' order by created_at limit 1").fetchone()
    if "token_line" in want:
        params_changed = sync_token_line(db, want["token_line"], admin, now)
    for profile in want["models"]:
        # the engine serves each model as "osmos-" plus its pack name
        m = {"id": "osmos-" + profile["pack"], "name": profile["title"]}
        row = db.execute("select meta,params from model where id=?", (m["id"],)).fetchone()
        if row:
            old = json.loads(row[0] or "{}")
            meta = with_tools(with_usage(old), want.get("tools"))
            if meta != old:
                db.execute("update model set meta=?, updated_at=? where id=?", (json.dumps(meta), now, m["id"]))
                changed = True
            params, effort = json.loads(row[1] or "{}"), profile.get("reasoning_effort")
            new = with_effort(params, effort, old.get("osmos_effort"))
            if new != params:
                meta["osmos_effort"] = effort
                db.execute("update model set params=?, meta=?, updated_at=? where id=?",
                           (json.dumps(new), json.dumps(meta), now, m["id"]))
                params_changed = True
        elif admin:  # no account yet: the next deploy adds it
            meta = with_tools({**with_usage({}), "osmos_effort": profile.get("reasoning_effort")}, want.get("tools"))
            db.execute(
                "insert into model(id,user_id,base_model_id,name,meta,params,created_at,updated_at,is_active) "
                "values(?,?,null,?,?,?,?,?,1)",
                (m["id"], admin[0], m["name"], json.dumps(meta),
                 json.dumps(with_effort({}, profile.get("reasoning_effort"))), now, now),
            )
            changed = True
    return "restart" if changed else "changed" if params_changed else ""


if __name__ == "__main__":
    con = sqlite3.connect(DB, timeout=30)
    with con:
        result = sync(con, json.load(sys.stdin))
    print(result or "ok")
