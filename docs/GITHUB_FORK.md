# Publish this branch on your GitHub (fork of `talkie-lm/talkie`)

Upstream: [https://github.com/talkie-lm/talkie](https://github.com/talkie-lm/talkie)

## One-time setup

1. On GitHub, **fork** `talkie-lm/talkie` to your account (the web UI “Fork” button).
2. On your machine, either clone **your** fork, or add it as a remote next to `origin`:

```bash
cd talkie   # this repo
git remote rename origin upstream
git remote add danvid git@github.com:Danvid1009/talkie_contaminations.git
git fetch upstream
git checkout -b contrib/contamination-framework
# … commit your work …
git push -u danvid contrib/contamination-framework
```

(If you prefer to keep `origin` as `talkie-lm/talkie`, add your fork under any name, e.g. `danvid`, and `git push -u danvid contrib/contamination-framework`.)

3. Open a **Pull Request** from `Danvid1009/talkie_contaminations:contrib/contamination-framework` → `talkie-lm/talkie:main` when you are ready, or share your fork link with collaborators first.

## What to show Duvenaud / maintainers

- `docs/CONTAMINATION_EXPERIMENT.md` — experiment design + phases A–C.  
- `tests/test_contamination.py` + `tests/fixtures/` — proof the rules behave on controlled examples.  
- `src/talkie/contamination/` — library + `clean_prompt_context` for prompt-time use.  
- CLI: `talkie contam audit …` or `python -m talkie.contamination --input …`.
