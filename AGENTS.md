# AGENTS.md: appleboblin/keyboard-model

This repo trains the small English language model that the owner's keyboard, `appleboblin/HeliBoard` (`~/github/HeliBoard`), bundles for next-word prediction and typo correction, in the size class of FUTO Keyboard's model (about 30 MB). It holds the data preparation, the typo generator, training, and export to GGUF for llama.cpp. Trained model files are published as GitHub releases, not committed.

The plans live in the owner's planning repo, `appleboblin/zhuyin-keyboard` (`~/github/zhuyin-keyboard`). Before design work, read issue #5 there (the decisions so far) and `docs/ml/MODELS.md` (the research behind them).

## Private data

The repo is public. The owner's own text (their Discord data export, the keyboard's typing log, and any model tuned on them) stays outside it: keep it under `~/keyboard-model-private/` or another path outside the checkout, and keep it out of commits, issues, PR text, logs and test fixtures. Code that reads it takes the path as an argument. Public training data is used only under a licence the repo records in `NOTICE`.

## Licence

The training code is Apache-2.0 (`LICENSE`). The trained model weights are
GPL-3.0 (`LICENSE-WEIGHTS`), because the open mix uses CC BY-SA 4.0 text.
Each training dataset and third-party file keeps its own licence, listed in
`NOTICE` with its attribution (e.g. FineWeb-Edu is ODC-By). Update `NOTICE`
whenever data or third-party code is added.

When the owner names a dataset or model, use it as asked without a licence
audit, and warn the owner of its source and any risk.

## FUTO

FUTO's model and code (`~/github/android-keyboard`) are under the FUTO Source First License. Read them to understand behaviour; write everything here fresh, and never copy their code or weights. Never open PRs, issues or comments on `futo-org/*`.

## Working agreement

- Don't assume how something should look or work: ask.
- Before a design or architecture change, propose 2–3 options with trade-offs and a recommendation. Nothing is final until the owner approves.
- Training runs on the owner's RX 7900 XTX (ROCm). Ask before starting a run longer than about an hour.

## Git workflow

- Never commit or push to `main`. Every change goes through a pull request into `main`, on a branch named for it in kebab case, e.g. `typo-generator`: `gh pr create --repo appleboblin/keyboard-model --base main`. Pushing the branch is fine when asked.
- Never run force pushes or history rewrites (`reset --hard`, `rebase`, `commit --amend`, `filter-*`), or commands that throw away uncommitted work (`clean -f`, `checkout -f`/`--`, `restore`). Print the exact command for the owner to run and say why it's needed.

## Commit and PR style

Write for someone who knows the keyboard but hasn't read the plans or the code.

- PRs are squash-merged. The PR title and description become the commit message, and GitHub adds "(#N)" to the title, so the owner can merge on GitHub without editing anything.
- PR title: a short, plain summary of what changed, e.g. "Generate typos from keyboard distances".
- PR description: a few short bullets, one per change, saying what changed and why in plain words. Say what was tested and what wasn't. No headings, no diff blocks: GitHub already shows the changes.
- When more than one model built or fixed a PR, one bullet in its description says so in plain words, followed by what each one changed, e.g. "Built by DeepSeek V4.1 Flash from issue #2; reviewed and fixed by Claude Opus 5.5". Add your own bullets; another model's bullets stay as it wrote them, apart from facts that have gone stale.
- Commits on the branch follow the same style: a short summary line and an optional bullet body, then the credit lines below.

## Credit lines

Every model that worked on a PR signs it with its own credit line, using its own model name and the address of the tool running it:

| Tool        | Address                 |
| ----------- | ----------------------- |
| Claude Code | `noreply@anthropic.com` |
| OpenCode    | `noreply@opencode.ai`   |

Running in a tool that isn't listed? Ask the owner for its address and add a row here in the same PR.

| You…                                                                   | Your line, at the end of…                        |
| ---------------------------------------------------------------------- | ------------------------------------------------ |
| wrote or changed files in a commit, including fixes a review asked for | that commit: `Co-Authored-By: <model> <address>` |
| posted a comment on a PR or issue: a review, a follow-up, a reply      | that comment: `Reviewed-by: <model> <address>`   |

e.g. `Co-Authored-By: DeepSeek V4.1 Flash 1017 <noreply@opencode.ai>`, `Reviewed-by: Claude Opus 5.5 <noreply@anthropic.com>`. When several models wrote a commit, it ends with one `Co-Authored-By:` line per model. A credit line belongs to the model it names: you write and change your own, and other models' lines and comments stay exactly as they wrote them.

`Reviewed-by:` is how the owner tells which model said what in a PR's conversation, so it lives on comments only. The PR description carries no credit lines at all: it becomes the squash commit's message and ends with its last bullet, and GitHub adds the commits' `Co-Authored-By:` lines when it squashes. Naming the models in a bullet, as above, is plain text, not a credit line. A squash message written by hand (`gh pr merge --squash --subject … --body …`) ends with every `Co-Authored-By:` line from the branch's commits, because GitHub doesn't add them to a message passed this way.

Credit lines are the only sign-off: no "Generated with Claude Code" line and no `Claude-Session:` line.
