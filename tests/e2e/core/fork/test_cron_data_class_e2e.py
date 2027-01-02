"""QA t_1dceffd4: cron data class through real `hermes cron` processes and a warm gateway."""
import json, re, subprocess
import pytest
from gateway.status import live_gateway_pid_for_home
from tests.e2e.core.providers._openai_helpers import Home, custom_chat_config, hermes_argv, wait_until
from tests.fakes.fake_llm_provider import FakeLLMServer
from tests.fakes.providers.chat_variants import CError, FakeChatVariantServer

pytestmark = pytest.mark.platforms("linux")
POL = {"default": "internal", "classes": {
    "internal": {"providers": "any", "fallback": True, "auxiliary": "any"},
    "confidential": {"providers": ["custom"], "fallback": False, "auxiliary": "same_provider_or_fail"}}}


def cli(h, *a):
    p = subprocess.run(hermes_argv(*a), cwd=h.project, env=h.env(), capture_output=True, text=True,
                       timeout=150, stdin=subprocess.DEVNULL, check=False)
    print("$", a, "->", p.returncode, "\nOUT", p.stdout[-900:], "\nERR", p.stderr[-900:])
    return p


def make(h, name, *extra):
    p = cli(h, "cron", "create", "1d", f"MARK-{name} say hi", "--name", name, "--deliver", "local", *extra)
    return re.search(r"Created job: (\S+)", p.stdout).group(1)


def hits(srv, name):
    return sum(f"MARK-{name}" in json.dumps(r["body"] if "body" in r else r) for r in srv.main_requests() + srv.aux_requests())


def test_cron_class_warm_gateway(tmp_path):
    with FakeChatVariantServer(lambda _r: CError(404, "model not found", code="model_not_found")) as primary, \
            FakeLLMServer(default_text="FROM-FALLBACK") as fb:
        cfg = custom_chat_config(primary.base_url)
        cfg["fallback_providers"] = [{"provider": "custom", "model": "fallback-model", "base_url": fb.base_url}]
        cfg["kanban"] = {"data_policies": POL, "dispatch_in_gateway": False}
        h = Home(tmp_path).write(cfg, {"OPENAI_API_KEY": "sk-fake"})
        try:
            control = make(h, "control")
            secret = make(h, "secret", "--data-class", "confidential")
            bad = make(h, "badclass", "--data-class", "confidential")
            cli(h, "cron", "run", control)
            assert hits(fb, "control") >= 1, "fixture does not bite"
            pid = wait_until(lambda: live_gateway_pid_for_home(h.hermes_home), 15, "warm gateway")
            cli(h, "cron", "run", secret)
            n_secret, p_secret = hits(fb, "secret"), sum("MARK-secret" in json.dumps(r, default=str) for r in primary.main_requests())
            edit = cli(h, "cron", "edit", bad, "--data-class", "nope")
            jobs_path = h.hermes_home / "cron" / "jobs.json"
            stored = {j["id"]: j.get("data_class") for j in json.loads(jobs_path.read_text())["jobs"]}
            raw = jobs_path.read_text()
            data = json.loads(raw)
            for j in data["jobs"]:
                if j["id"] == bad:
                    j["data_class"] = "nope"
            jobs_path.write_text(json.dumps(data))
            cli(h, "cron", "run", bad)
            p_bad = sum("MARK-badclass" in json.dumps(r, default=str) for r in primary.main_requests())
            # order swap: an internal job after the confidential one still falls back (no sticky class)
            before = hits(fb, "control")
            cli(h, "cron", "run", control)
            res = dict(pid=pid, same_pid=live_gateway_pid_for_home(h.hermes_home) == pid, secret_fallback=n_secret,
                       secret_primary=p_secret, edit_rc=edit.returncode, stored_after_edit=stored[bad],
                       bad_fallback=hits(fb, "badclass"), bad_primary=p_bad, control_again=hits(fb, "control") - before)
            print("RESULT", json.dumps(res))
            assert n_secret == 0 and p_secret >= 1
            assert edit.returncode != 0 and stored[bad] == "confidential"
            assert res["bad_fallback"] == 0 and p_bad == 0
            assert res["control_again"] >= 1 and res["same_pid"]
        finally:
            cli(h, "gateway", "stop")
