# Agent instructions

## Committing
- Never commit notes, ledgers, runbooks, restore instructions, internal paths,
  hostnames, node names, usernames, emails, private IP addresses, internal
  ports, or credentials. This applies to *history* too: a file committed once
  stays readable forever, even after you delete it in a later commit.
- Internal artifacts (ledgers, GPU/queue notes, incident timelines, prod state
  dumps, `.env` files, `*.sqlite`, logs) never belong in this repo.
- Install the hooks once per clone:
  `pre-commit install --hook-type pre-commit --hook-type commit-msg --hook-type pre-push`
- Before every push, run the scans and fix what they report:
  `python3 .githooks/internal-scan.py --all`,
  `gitleaks git --config .gitleaks.toml --log-opts=--all --redact .` and
  `trufflehog git file://$PWD --results=verified,unknown --fail`.
- If a scan reports a match you believe is a false positive, say so and stop.
  Do not add an allowlist entry, do not use `--no-verify`, and do not weaken a
  rule without the owner's approval.

## History
- Never force-push or rewrite history without the owner's explicit approval
  for this repo. Never delete a repo, branch or tag, or change visibility.
- Never embed a credential in a remote URL, a git config, a workflow env, or a
  committed file. Use the environment or a secret store.
