"""Smoke test for twkit. Run from the workspace root:  .venv/bin/python -m twkit.selftest
Starts the sites (UI versions 1 then 4) and stops them again."""
import twkit


def check(label, ok):
    print(f"  [{'ok' if ok else 'FAIL'}] {label}")
    if not ok:
        raise SystemExit(1)


def main():
    ds = twkit.load()
    print("dataset")
    check("226 tasks", len(ds) == 226)
    check("29 dev + 197 held-out", len(ds.dev) == 29 and len(ds.heldout) == 197)
    t = ds[163]
    check("lookup by id", t.id == 163 and t.sites == ("news",) and t.split == "dev")
    check("withdrawn tasks are not available", 96 not in ds and 217 not in ds)
    check("filter by site + type", all("news" in x.sites and "number" in x.answer_type for x in ds.filter(site="news", answer_type="number")))
    check("filter by text", all("mattel" in x.intent.lower() for x in ds.filter(text="Mattel")))
    check("no gold / plan on Task", not any(hasattr(t, a) for a in ("eval", "reference_answers", "additional_instructions")))
    check("held-out score is refused", _raises(PermissionError, lambda: ds[1].score("x")))
    check("dev score works (FAIL verdict, no crash)", ds[163].score("zzz").passed is False)
    check("unknown version rejected", _raises(ValueError, lambda: twkit.Sites(7)))

    print("sites + environments")
    with twkit.Sites(version=1) as sites:
        check("up at version 1", sites.is_up() and twkit.Sites.running_version() == 1)
        env = ds[163].env(headless=True)
        obs, _ = env.reset()
        _, reward, *_ = env.step('send_msg_to_user("February 24, 2023")')
        env.close()
        check("dev episode: correct answer -> reward 1.0", reward == 1.0)
        env = ds[1].env(headless=True)
        env.reset()
        _, reward, *_ = env.step('send_msg_to_user("Biology")')
        env.close()
        check("held-out episode: reward hidden (0.0)", reward == 0.0)
        sites.switch(4)
        check("switch to version 4", twkit.Sites.running_version() == 4 and sites.themes["shop"] == "webshop2015")
        got = [t.id for t in ds.dev.filter(site="webshop").iter_version(4)]
        check("iter_version yields tasks", len(got) > 0)
    check("sites stopped on exit", twkit.Sites.running_version() is None)
    print("all checks passed")


def _raises(exc, fn):
    try:
        fn()
    except exc:
        return True
    return False


if __name__ == "__main__":
    main()
