# Harden pass in the app (2026-12-01)

Source: the re-run design critique of the current UI (23/40), its three resilience issues.
Base: the tip of PR #9's branch (first-run path), since both touch the same files.
Plan: `/Users/darren/.claude/plans/federated-finding-raccoon.md`.

Keyboard access
- [x] File pickers are real buttons (were labels around a hidden input, unreachable by Tab)
- [x] `#l-pick` is `disabled`, not a class
- [x] Focus ring shows on the selected nav item and segment (carbon on the signal and paper fills)
- [x] Nav is a nav with `aria-current`; segmented controls are groups with `aria-pressed`
- [x] Messages announce (`role="status"`); job bars are progress bars; terms box scrolls by keyboard
- [x] The status square stops pulsing under reduced motion

Lost service and errors
- [x] A failed poll keeps the last overview on screen (`state.stale`); `state.ov` stays null, so every
      existing "nothing may start" gate still holds
- [x] One banner at the top of the main area on every tab: lost service, or the last error (dismissable)
- [x] Error toasts stay until dismissed (button or Esc)

Guardrails
- [x] Stop pool asks first when Macs or unfinished jobs are on a pool hosted here
- [x] Cancel on a job asks first
- [x] Hosting is a state line ("Hosting" / "Not hosting"); Start hosting hides while hosting; Stop pool
      takes the danger style while a pool is hosted here
- [x] The address shown and copied includes the port
- [x] "Closing this window leaves the pool running" and the firewall line are body-size text

- [x] Tests, browser check, detector
- [ ] Rebuild + reinstall the app
- [x] Committed on `claude/harden-app-shell`, stacked on PR #9's branch (not pushed)

## Results

Full suite: 774 passed, 0 failed (770 before, 4 new). Web tests: 86 passed (82 before; 4 new, 1 updated). The four new tests and the
updated hosting test fail against app.js at 8bdf4b2.

Checked in Chromium at 1280×820 against the shell alone on a spare port with an empty home:
- Tab from the Model field lands on "Choose file", and Enter calls the file input's click.
- The focus ring on the selected nav item and segment computes to carbon on its fill.
- The shell was stopped for real: the banner appeared with the time of the last answer, the sidebar
  read "No connection", Start hosting was disabled; after a restart the banner cleared by itself.
- With a hosted pool simulated in the page (no real pool started): figures stayed on screen when the
  overview began failing; "Hosting" state line, Start hosting hidden, Stop pool in the danger style;
  Stop pool and Cancel each asked, sent nothing when declined, and Cancel posted once when confirmed;
  the last error showed on the Contributions tab and stayed dismissed across polls; an error toast was
  still up after 7 s and closed on its button and on Esc; an ordinary toast left after 3.5 s.

Not verified: the native file dialog opening from the new buttons in the real WKWebView window (the
test replaced the input's click to avoid opening a dialog), VoiceOver output, and Cancel's confirm in
the Node harness (its document listeners are stubs, so that one was checked in the browser only).

Detector: 47 before, 46 after. One 11 px hint became body text. The new "Dismiss" buttons first used
the 10.5 px small-button size and were flagged; they now use the full button type size (11.5 px) with
compact padding, and add no finding.

## Decisions worth a second look

- The stale overview is kept apart from `state.ov` rather than behind a "lost" flag: tests and gates
  that read `state.ov` as "what the shell says now" stay true.
- While the shell is away only the start/stop buttons that were already gated are disabled. Submit job,
  Send and the model buttons stay enabled and fail with an error if pressed.
- Stop pool with nobody on the pool does not ask. Clear chat still does not ask.
- Left out on purpose: terms in the main area, a live region on the chat log, an error history.

# First-run path in the app (2026-11-30)

Source: a design critique of the app window; its top issue was that a new user has no path.
Base: SlashComputeFinished main at 48cb2e8. Branch: claude/impeccable-critique-cfc79d.
Plan: `/Users/darren/.claude/plans/federated-finding-raccoon.md` (written against an older base, see below).

- [x] Pool is tab 01 (Pool, Contributions, Usage, LLMs); Cmd/Ctrl+1–4 switch tabs
- [x] The first poll picks the landing tab: Pool with no pool reachable, Contributions otherwise
- [x] A next-step button in the sidebar status block: "Set up a pool", then "Contribute this Mac", hidden
      once this Mac contributes, and never shown on the tab it leads to
- [x] Sign in with Google is replaced by a reason line while no pool is reachable (it was a disabled
      button); it is a quiet button while a next step shows, so the sidebar has one primary action
- [x] The contribute button says when it will also host a pool, and in Join/Public mode with no pool
      it opens the Pool tab instead of calling `/api/start`
- [x] Top contributors' empty line no longer wraps one word per line (it sat in the 34 px rank column)
- [x] Tests: nav order and no pre-selected view; a Node DOM test of landing, next step, sign-in and the
      contribute button in each state
- [ ] Rebuild + reinstall the app (the installed one still carries the old shell)
- [ ] PR to SlashComputeFinished

## Results

Web tests: 82 passed (`tests/test_web.py`, `tests/test_web_inference.py`). The new DOM test fails against
app.js at 48cb2e8. Full suite: 770 passed, 0 failed (769 at base, 1 new). `node --check` on app.js passes.

Checked in Chromium at 1280×820 against the shell alone on a spare port with an empty home. With no
pool (live): lands on Pool, Cmd+2 switches tabs, the reason line replaces sign-in, the contribute button
reads "Host a pool and start contributing", the sidebar still fits without scrolling. With a pool up
(the overview answer was changed in the page; no real pool was started): lands on Contributions,
"Contribute this Mac" shows on other tabs, sign-in is quiet until this Mac contributes.

Not verified: the installed app's own window (WKWebView), and the real "Host a pool and start
contributing" call with its toast, which starts a coordinator on the LAN.

The design detector reports the same 47 findings before and after (all small type, 10.5–11 px).

## Decisions worth a second look

- The work was first done on a worktree 151 commits behind main (it still had the Grants tab and the
  password form) and then redone here. The critique that prompted it scored that older UI.
- Below 760 px wide the sidebar status block is hidden, and the next-step button with it; the landing
  tab and the contribute button's label still apply there.
- The zero tiles on Contributions stay. With Pool as the landing tab the Host/Join/Public control is the
  setup choice.

# Hermes scan of 390278a: eight open major bugs (2026-11-30)

Source: Hermes OS dashboard, Repos tab, SlashComputeFinished, scanned at main 390278a.
Base: SlashComputeFinished main at 390278a. Branch: claude/slash-compute-bugs-e59b10. Baseline: 739 passed.

- [x] `google-password-account-preclaim-0002` (what was left of it): a sign-in that found its account
      and was then overtaken by another Google identity taking that account over still got a session.
      Sessions are now issued under the lock that rebinds accounts, for the identity that signed in.
- [x] `oauth-cutover-locks-out-legacy-pool-3b39`: password sessions and hashes are retired only once a
      Google client ID is set; what is retired is kept in `retired_passwords` / `retired_sessions`.
- [x] `stale-oauth-callback-undoes-signout-d96a`: the shell has one current sign-in. Starting another,
      signing out or changing pool ends it, checked again under the settings lock before the session is
      stored; a session obtained by a superseded sign-in is ended at the pool.
- [x] `fabricated-training-flop-payout-0003` (what was left of it): a sampled step is paid only if its
      replay passed. Not handing one over costs the node what it was held for in the epoch so far,
      stage stopped or not; a check nobody could make costs the sampled step.
- [x] `evicted-bundles-forfeit-honest-earnings-c6e7`: agents keep a step's bundle until the coordinator
      has acknowledged its report (on disk once it leaves the ring, and past the end of the stage);
      Stop waits up to 10 s for the coordinator to ask for the last steps.
- [x] `orphaned-replay-blocks-training-credit-3a34`: a restart closes the stage rows it interrupted, and
      a queued replay of an epoch that is gone times out even without a recorded stage end.
- [x] `crash-releases-rejected-training-hold-172c`: a verdict and its forfeit are one transaction; a
      hold with a failed replay on record is returned to the job, never paid.
- [x] `recovery-reuses-rejected-checkpoint-c8b0`: a failed check drops the checkpoints from the rejected
      step on and the job resumes from the newest one before it; an epoch already running from one of
      them is restarted; a late upload from the aborted epoch is refused.
- [x] Docs: troubleshooting (earnings table), google-sign-in (upgrade, rollback SQL), README
- [ ] Rebuild + reinstall the app (the installed one still carries the old agent and shell)
- [ ] PR to SlashComputeFinished

## Results

Full suite: 769 passed, 0 failed (739 at base; 30 new tests, 8 changed for the new rules). The 38 new or
changed tests fail against the source at 390278a. One full run under machine load ~37 had two
LLM-inference timing tests fail (`test_mixed_load_with_a_node_dropped_mid_run`,
`test_remove_mid_reply_lets_the_reply_finish`); they pass alone and in the next full run.

Not verified: a real pool (two Macs, a real replay failing), a sign-in against real Google, and the
installed app. Hermes still lists the eight bugs until this is merged to main and rescanned.

## Decisions worth a second look

- On a pool with one Mac nothing can be replayed, so the sampled steps (5%) are never paid: their FLOPs
  go back to the job. Before, they were paid unchecked after the 300 s wait.
- A Mac that does not hand over a sampled step loses what it was held for in that epoch so far, even
  the first time (before: that one step, and nothing at all once its stage had stopped). An agent from
  before this change, connected to a new coordinator, can hit this after a long reconnect.
- A completed job whose adapter rests on a rejected step is flagged in its `error`, not rerun.

# Remove grants and the credit split

Base: SlashComputeFinished main at 6c1f808. Branch: claude/remove-grants-feature-6a8611.
Plan: `/Users/darren/.claude/plans/can-you-remove-the-calm-kettle.md`. Baseline: 764 passed.

- [x] Account moderation (`flag_user`, `list_flags`) moved from `Grants` into `Auth`; the admin flag
      routes are unchanged
- [x] Grants are gone: `community/grants.py`, `web/sample_grants.py`, the coordinator's `/grants*` and
      `/admin/grants/*` routes, the shell's `/api/grants*` routes, the `Grant` / `GrantComment` models,
      `Credits.donate` / `allocate_pot`, `CreditTxn.grant_id`
- [x] The credit split is gone: every earning (a training step's hold, LLM hosting, `contribute`) is the
      earner's in full; no `grant_split` in the profile, the account's public view, the launcher settings
      or the overview; the summary no longer reports `lifetime_to_grants` / `lifetime_kept`
- [x] App: four tabs (Contributions, Usage, Pool, LLMs); Top contributors moved to Contributions, fed by
      `/community/leaderboard` through the coordinator proxy, with the overview's ranking of the pool's Macs
      as the fallback; shell generation 12
- [x] Kept on purpose: the `users.grant_split` column (old databases have it NOT NULL), the `donate` /
      `receive` / `allocate` balance kinds (old ledgers hold such rows), the community pot for a share no
      host may earn. Old `grants` / `grant_comments` tables are left in place, unread
- [x] Tests: grants cases removed; new ones for a pre-removal database (opens, balances unchanged, new
      sign-in, full payout), the removed routes (404), legacy `grant_split` in a settings file and in
      request bodies, the leaderboard on Contributions
- [x] README, docs/google-sign-in.md, terms text
- [ ] Rebuild + reinstall the app (the installed one still carries the old shell)
- [ ] PR to SlashComputeFinished

## Results

Full suite: 739 passed, 0 failed (764 at base; the grants and split tests are gone, new ones for what
replaced them in their place). `node --check` on app.js and `uv build` pass.

Checked in a browser against a throwaway pool (real coordinator and shell on spare loopback ports, three
seeded accounts, one of them stored with a 40% split): four tabs, three tiles and the leaderboard on
Contributions with the signed-in account marked, no split slider, no console errors, no request to
`/api/grants`, no sideways scroll at 375 px.

# Hermes scan bugs (payout before verification, password account preclaim) and Google-only accounts

Base: SlashComputeFinished main at 9994123 (the commit Hermes scanned). Branch: claude/hermes-bugs-google-auth-bef01f.
Plan: `/Users/darren/.claude/plans/first-of-all-lets-iterative-thacker.md`. Baseline: 736 passed.

- [x] `fabricated-training-flop-payout-0003`: a step is charged to the job but held for the node
      (`EarningHold`); paid when the epoch has ended with no replay of it open; a failed replay returns the
      node's whole hold to the job, ends the epoch and excludes the node; a kept-back sampled step is not
      paid and the second in an epoch counts as failed; a step billed above what its replayed rows cost fails
- [x] Replays that nobody will finish no longer stay open for ever (fetch timeout, queue timeout after the
      stage ended, a coordinator restart); a public pool never lets an account replay its own work
- [x] `google-password-account-preclaim-0002`: no passwords at all. Accounts are Google accounts; an old
      password account is taken over by the first verified Google sign-in with its email; the upgrade ends
      every session a password opened and blanks the hashes
- [x] No change writes back a row read earlier (`Database.update`, column-only): a stale profile save
      cannot undo a ban or a takeover; `_issue` re-reads the ban
- [x] ID tokens checked locally against Google's keys (PyJWT), bound to the pool by a single-use nonce
- [x] App: Sign in with Google through the system browser (loopback redirect to the shell, PKCE, state);
      shell generation 11; the form and its register/login routes are gone
- [x] Tests moved to a stubbed Google (`tests/accounts.py`); new: test_earning_holds, test_accounts,
      test_google_sign_in
- [x] docs/google-sign-in.md, troubleshooting, README
- [ ] Create the Google Cloud OAuth client (Desktop app) and put its id/secret in `common/config.py`
- [ ] First real sign-in in the app (needs the client above); confirm the loopback redirect with a path
- [ ] Rebuild + reinstall the app and check a training job's earnings go pending then paid
- [ ] PR to SlashComputeFinished

## Results

Full suite: 764 passed, 0 failed (736 at base; the password-era tests are gone or folded into the new files).
Not verified: a sign-in against real Google (no OAuth client exists yet), and nothing was checked in
the installed app.

# Jobs stuck on "starting", and the LLM Send button that can't be clicked

Base: SlashComputeFinished main at f43b677 (byte-identical to the installed /Applications/compute.app).
Branch: fix/job-start-and-llm-send. Plan: `/Users/darren/.claude/plans/make-sure-you-are-sharded-nest.md`.
Baseline: 518 passed (2 sandbox tests fail only when the checkout lives under /private/tmp).

Evidence (live logs + coordinator.db on this Mac): 18 of 37 cancelled jobs were assigned and never ran
a step (11 with Min Macs 1). The agent awaited the whole HF download inside its message loop (10 min
for a 7B today, ~36 min on Oct 3), so cancels, new assignments and shutdown went unread; the coordinator
freed the Mac on cancel and sent the next job straight to it. LLMs: no node was serving, so Send was
disabled with no reason; Start serving went through /api/start and could restart the stuck agent.

- [x] Agent: model download in a killable child (`agent/fetch.py`), off the message loop, with progress
      in heartbeats and status.json; every stop reports StageFinished(cancelled) once; shutdown mid-download
      takes ~2 s
- [x] Coordinator: a cancelled/aborted Mac takes no new work until its agent confirms (60 s fallback unless
      its heartbeats still name the job); stage_runs closed on cancel and for lost nodes
- [x] Start timeout counts from the last progress (download bytes, a stage ready); prefer other Macs after a
      stall; peer handshake waits for a neighbour still downloading
- [x] Scheduler: a job needing more Macs than the pool has waits with a reason without blocking the queue;
      Min Macs defaults to 1; datasets checked at submit
- [x] UI: job card shows download progress / loading / ready and the last try's error separately
- [x] LLMs tab: reason box under Send with the fixing button (start serving, make head, lend N GB);
      `/api/inference` starts/stops only the LLM node; node exit reasons surfaced; pid recorded at spawn;
      paused heads don't make models servable; per-model `min_memory_gb`
- [x] Window always loads the current app.js/app.css (versioned, no-cache); shell generation 7
- [x] docs/troubleshooting.md
- [x] Full suite, stress loop, rebuild + reinstall the app, verify in the real app
- [ ] PR to SlashComputeFinished

## Results

Full suite: 550 passed, 0 failed (518 at base; 32 new tests; one stale test patch removed).
Stress: the 15 download/cancel/preempt/shutdown agent tests, 200 runs in a row: 0 failures, slowest run 7.4 s (each run capped at 90 s, so a hang would have shown).

Verified in the reinstalled /Applications/compute.app (installed package diffed equal to src):
- **Cancel mid-download** (Qwen2.5-14B, 8.3 GB, never cached): the card showed "Downloading the model
  on MacBookPro: 331 MB of 7.7 GB (4%) · assigned 31s ago"; Cancel at 0.55 GB killed the download in
  73 ms, the agent reported the stop and the coordinator freed the Mac in the same second; its
  stage_run closed as "cancelled".
- **The next job runs**: a 0.5B job submitted right after went starting → running in 11 s and
  completed 10 steps in 15 s (on Oct 6 the same sequence sat on "starting" until cancelled).
- **LLMs tab**: pool offline → "Start or join a pool first"; pool up → "No Mac is serving
  Llama-3.2-3B… yet" with **Start serving on this Mac**; one click started the node against
  127.0.0.1 (not the stale 10.171.167.131 join URL) and left the training agent's pid alone; then
  "needs 9 GB lent…; this Mac lends 8 GB. A reply would fail." (a chat at 8 GB indeed failed:
  "needs 6.9 GB … only 6.7 GB usable"); **Lend 9 GB and restart serving** → Send enabled → the chat
  answered "2 plus 3 equals 5." at 24.6 tok/s.
- **Found while verifying**: a starting job's card changed every poll, so the job list was rebuilt
  every 2 s and its Cancel button replaced under the pointer (clicks lost). Cards now update in place;
  checked the button element survives polls and the UI Cancel works.

Not verified: a multi-Mac pool (one Mac here), and a 14B download all the way through (8 GB).
Follow-up (pre-existing, seen on Oct 3 too): replay verifications of single-stage jobs log
"bundle no longer held".

# Reliability bugs: peer links, agent races, reconnects, scheduling, checkpoints, ring memory, tick

Base: RizzyRoger/SlashCompute main at b357ee3. Branch: fix/reliability-bugs. Baseline: 472 passed
(non-integration). Plan: `/Users/darren/.claude/plans/solve-these-bugs-transient-lamport.md`.

- [x] 1. Peer links: keepalive, recv/send/connect timeouts, coordinator stall watchdog
- [x] 2. Peer links survive a dropped connection (seq/ack/retransmit); schedule drops stale/duplicate frames
- [x] 3. Verification ring in host memory, released with the stage
- [x] 4. Agent daemon: one stage handle under a lock, stale commands ignored, atomic status file
- [x] 5. Control messages sequenced, acknowledged and replayed across a reconnect within a grace window
- [x] 6. Transactional epoch start with rollback
- [x] 7. Checkpoint merges serialized per job, atomic, never rewriting a recorded step
- [x] 8. Coordinator: independent loops, WAL, stall-aware heartbeat expiry, blocking work off the loop
- [x] Full suite + integration tests, review the diff, push to SlashComputeFinished

## Results

Full suite: 518 passed, 0 failed (472 at base; 46 new tests). Integration (real coordinator + 2 agents) passes.

- **Stress:** 200-300 in-process runs of a resilient link with three connection cuts each delivered
  every frame exactly once, in order. A 2-stage training run over real TCP with three cuts gives the
  same losses as the in-memory reference.
- **End to end:** a real coordinator and 2 sandboxed agents (the macOS default the integration test
  skips).
  - Freezing one agent daemon (SIGSTOP) past the heartbeat timeout: the coordinator held its place,
    the agent resumed and replayed 206 messages, and the job finished with 0 recoveries.
  - `kill -9` on a worker: reported at once as "worker exited with code -9"; the job recovered from
    its checkpoint once and completed.
- **Found while verifying:**
  - silent drops (no socket close) evicted reliable agents at the heartbeat timeout; they are now
    held like a disconnect
  - a sender retransmitting into a connection the peer had abandoned waited out the whole window;
    links now abort when their read side ends, and bound retransmission at 60 s
  - shutdown could hang when it ran before the agent's Welcome was handled
  - three review findings: spawn failures waited for the 15-minute start timeout, a resume racing a
    close hung LinkServer.close(), and send() succeeded after a link gave up
- **Not verified:** a real multi-Mac run over Wi-Fi, and coordinator restarts (sessions are in
  memory, so a restarted coordinator still restarts epochs from their checkpoints, as before).

# Test every feature and fix bugs (one agent per bug)

Base: RizzyRoger/SlashCompute main at a9758ba (PR #14). Branch: claude/slashcompute-testing-bugs-e28013.

- [x] Baseline suite (the cluster test "failure" was a hidden .pth, see lessons)
- [x] QA agents in parallel: training coordinator/agent, community, web shell + launcher, LLM inference (real llama.cpp b11160), core libs/packaging
- [x] One fixer agent per confirmed bug, each with a regression test; merged here
- [x] Feature: one-time 1 PFLOP welcome credit on sign-in (SLASHCOMPUTE_WELCOME_FLOPS, 0 disables)
- [x] Full suite + real end-to-end inference check
- [x] Working models: Qwen3.5-0.8B-Q4_K_M and Qwen3-8B-Q4_K_M GGUF in ~/models (8B: ~17 tok/s on one M1 Pro)
- [x] PR to RizzyRoger/SlashCompute (critical fixes)
- [x] Minor follow-ups (second PR): CLI 404 traceback + session token, rejected jobs reappearing after restart,
      stale job error, reasoning_content in non-streaming replies/UI, coordinator slow to stop on SIGTERM

## Results (minor pass)

Full suite: 421 passed, 0 failed. Real run with Qwen3.5-0.8B: a non-streaming reply that ran out of tokens while
thinking now returns its reasoning_content (was an empty reply); the coordinator exits 0.16 s after SIGTERM (was >6 s).

## Results (critical pass)

Full suite: 410 passed, 0 failed (base: 277 passed, 1 failed). Real run with Qwen3.5-0.8B split across two
nodes: correct answer, malformed request -> 400 with the pipeline intact, a request right after a mid-stream
disconnect returned in 0 s (was 48 s).

Highest-impact fixes: public-pool nodes could bill/abort/finish other users' jobs and take over node ids; the
local shell's HTTP client reused the last user's session cookie for any caller and had no Origin/Host check;
credit double-spend and settle races; NaN budgets queued free jobs; concurrent signups all became admin; bad
chat requests broke and re-formed the LLM pipeline twice; disconnected streams kept generating; requests
without max_tokens were billed for 256 tokens but generated to the end of the context.

# Clear inference errors, memory controls, and agent/test robustness

Base: GitHub main at 6034d56. Branch: fix/inference-errors-and-memory.

Trigger: uploading a 16.8 GB qwen35 GGUF while joined to a coordinator built before PR #4 failed
with a bare "Not Found"; the GGUF itself parses fine.

- [x] Coordinator capability: launcher reports `inference_supported` from /health; the shell refuses
      model upload and chat with a clear "this coordinator predates LLM inference" error (409)
      before streaming any bytes; the LLMs tab explains it instead of "No models yet".
- [x] Inference node: while it cannot register, write status.json (connecting / unsupported +
      reason) instead of leaving a stale "available" from an older run; 404 on /inference/ping
      logs "coordinator has no LLM inference (update it)".
- [x] Training agent: reconnect with backoff when the coordinator is down or restarts, instead
      of exiting with a traceback (seen at 13:23 and 13:25 in agent.log).
- [x] Memory controls: report this Mac's RAM; training gets a `memory_gb` setting (0 = auto)
      passed as --max-memory-gb and honoured up to the Metal working set; both training and LLM
      memory become sliders sized to the Mac with an "Auto (N GB)" stop.
- [x] Tests: inference harness and late-agent test isolate status/agent files (they wrote to the
      real ~/.slashcompute/inference/status.json and read the real agent status).
- [x] Regression tests for each item; full suite; compare with the known base failure
      tests/test_pipeline.py::test_pipeline_matches_single_stage_reference.
- [x] Review the diff.

## Results

Full suite: 277 passed, 1 failed in 69.79 s. The failure is the known training-loss assertion at
tests/test_pipeline.py:56 with identical numbers on main (6.274 vs 6.088). 9 new tests: unsupported
coordinator (node status, shell 409 with nothing forwarded, launcher capability), agent reconnect after a
1012 restart and stop on a 4003 refusal (both fail on the old daemon), memory setting round trip / argv /
restart-on-change / benchmark honouring the choice, RAM in status. No file under ~/.slashcompute changed
during the run.

Also fixed while verifying in the browser: the LLM model list and pipeline card cached their empty-state
text by data alone, so "Start or join a pool first." stuck after joining; their render keys now include
the state that text depends on.

Checked in a browser against the real pre-inference coordinator at 10.171.167.131 (shell on a temp home):
pill "Pool has no LLMs", explanation in the model list, upload disabled, both memory sliders sized to the
16 GB Mac (max 12 GB) and saving on release.

Not done: the installed /Applications/compute.app bundles its own copy, so these fixes reach it only
after the app is rebuilt.

## Previous: Fix confirmed public-pool and launcher bugs (PR #6, merged)

Full suite at that time: 268 passed, 1 failed (the known pipeline loss assertion, reproduced on main).

# UI bug sweep: screen sizes and everything else (2026-10-06)

Reported: the Stop contributing button leaves the UI at small window sizes and looks wrong at very
large ones. Approach: parallel read-only hunts → parallel fixers (one owner per file) → browser pass
on the shell served from a scratch home → repeat until a hunt finds nothing → rebuild and reinstall
/Applications/compute.app and check there (fixes count only in the installed app).

- [x] Round 1 hunt: layout (index.html/app.css), app.js logic, shell/server/controller
  - Verified in the browser: at 1280x600 the Contribute card is 275px tall with 322px of content, so #c-toggle renders 86px below the card and off-screen; at 2560x1400 it sits 675px below the sliders. Cause: `#view-contributions.view.is-on { height: calc(100dvh - 56px) }` + `.btn.block { margin-top:auto }`.
  - Hunts: layout 1 high/4 med; app.js 5 high/10 med/16 low; shell+server+controller ~8 med-high (blocking proxy, cookie leak to other pools, non-atomic launcher.json, stale pids, no min window size, private-mode cookie wipe)
- [x] Round 1 fixes (commit d360ade): CSS/HTML, app.js, controller, server, native window
- [x] Browser pass (scratch shell on :8790 against an isolated coordinator on :18765): button inside its card at 1021x640, 1280x600, 1280x792, 2560x1400; Start → Contributing · 50% with the Mac block → Stop → idle; Pool header one row at 900; 760 layout; no console errors
- [x] Round 2 hunt: UI 0 high/4 med/13 low; backend 2 high (shell freezes on the launcher lock from async handlers; psutil.net_connections raises AccessDenied on macOS so replacing an old shell crashed the launch) / 4 med / 9 low
- [x] Round 2 fixes (app.js+css, server, controller+discovery, window); browser re-check at 960x640, 1280x600/792, 2560x1400 incl. Start → slider save → Stop; full suite 615 passed
- [x] Round 3 hunt: 0 high, 0 medium, 11 low → all fixed (restart state from a snapshot flag, terms fetch on the poll timeout, sign-out survives an unreachable pool, link drops never navigate, join/public addresses kept apart, shell stores and rebinds sign-in tokens, locked read-modify-write for settings, bounded overview snapshot, killpg for hung agents, psutil>=6.0)
- [x] Full suite: 586 after round 1, 615 after round 2 (the known pipeline-loss test deselected)
- [ ] Rebuild the DMG, reinstall, verify in /Applications/compute.app
- [ ] Review + lessons

## Review (2026-10-07)

- Three commits on `fix/ui-screen-sizes`: d360ade (round 1), 990a637 (round 2), and round 3. Full suite
  after each round: 586 → 615 → 623 passed (the known pipeline-loss test deselected). Shell/launcher files: 191.
- The reported bug: the Contributions view pinned its height to the viewport, so the Contribute card was
  whatever space was left (275px at 1280x600, 168px at 1021x640) and the Stop button rendered 86-105px
  below the card and off-screen once contributing added the Mac block; on tall windows it sat 500-675px
  below the sliders. Cards now size to content; verified at 960x640, 1021x640, 1280x600/792, 2560x1400.
- Also fixed (highest first): shell freezing on the launcher lock from async handlers; psutil
  AccessDenied crashing the launch when an old shell was on :8766; the session cookie leaking to other
  pools; non-atomic launcher.json writes; stale pids trusted and signalled; settings/sign-in during a drain
  silently stopping contributing; public-pool connect deadlock; double pledges; polls piling up and
  landing out of order; sliders snapping back mid-drag; no minimum window size; signed out on every launch.
- Verified in a scratch shell against an isolated coordinator (never the live pool), plus a rebuilt DMG
  whose bundled package diffs clean against src. Installing it over /Applications/compute.app is the
  user's call (their live pool runs from that bundle).
- Not done: the LLMs tab's Send button still sits ~27px below the fold at the default window (needs a
  structural change); a GPU share change still applies at the next Start (the hint says so; README aligned).

# LLMs tab: Unload, Serve switch and Remove per model (2026-10-07, branch feat/llm-model-controls)

Plan: /Users/darren/.claude/plans/great-this-project-is-cheerful-koala.md. Baseline: 184 passed
(tests/inference, test_web_inference.py, test_web.py).

- [x] Coordinator: `disabled`/`removed` statuses, guarded resurrection paths, `_check_model`, `mgr.unload`,
      `set_serving`, `remove_model`, routes `/models/{unload,serving,remove}`, DELETE = remove without Trash, status fields
- [x] Node: `remove_model` command (Trash user copies, delete app copies, all shards, rescan + report),
      `--trash-removed` gate from the launcher (LAN modes only), start/stop leak fix, skip dotfiles
- [x] UI: per-model rows (state tag, Unload / Stop serving / Serve / Remove / Add back / Remove again),
      stable render keys + in-place patch, confirm, pipeline card, chat select + why box, admin gating
- [x] Docs: troubleshooting LLMs tab
- [x] Tests: model controls suite, node runtime, auth matrix, DOM harness
- [x] Review workflow + fixes; race tests looped; full suite
- [x] Scratch pool in the browser (coordinator :18765, shell :8790, two fake nodes): Unload, Stop serving +
      refusal + Serve under Send, Remove of an upload (pool + pushed copies deleted), Remove to the real Trash,
      a file moved away by hand reported in ~2 s, a kept copy, Add back; 760 px layout; no console errors
- [x] Rebuild DMG (llama.cpp b11160 from the previous bundle); installed to /Applications/compute.app (old
      bundle backed up in the session scratchpad); installed slashcompute diffs clean against src; the scratch
      pool run with the installed Python moved a test GGUF to the Trash through PyObjC
- [x] In the installed app on the user's pool (with their OK): Start serving brought up the coordinator and a node
      with --trash-removed; removed the stale Qwen3.8-27B and Llama-3.2-3B (confirm: "No Mac has a copy");
      Stop serving Qwen3.5-0.8B refused chats (HTTP 404 + Serve under Send) and stayed stopped across Stop,
      app quit and relaunch; Serve; a real llama.cpp reply (512 tokens, done); Unload stopped the pipeline and
      llama-server with no error on the Mac. ~/models untouched.

## Review (2026-10-07)

- Commits on `feat/llm-model-controls`: the feature (c8564a9) and the review fixes. Full suite 688 tests:
  all pass except one timing test in tests/test_transport.py that passes on its own (machine load).
- Each model in the LLMs tab now has Unload (not sticky), a pool-wide Stop serving / Serve switch (sticky,
  chats refused with a one-click Serve), and Remove (a tombstone; copies the pool sent are deleted, other
  copies go to the Trash on LAN pools and stay on public ones; Add back or a re-upload restores it).
- Two review rounds (15 confirmed findings, then 6) fixed: a foreign pool deleting this Mac's own uploads,
  case-insensitive APFS name matches, stale offline node rows pinning a removed model, a failed upload
  delete orphaning the file, stop-before-start leaks, a stuck shutdown when anyio swallowed a cancel, split
  models reported before all parts arrive. Nodes now rescan their model folders when they change.
- Not done here: whole-Mac Stop serving still kills the reply in progress (only the toast was fixed; a
  separate task was suggested); llama.cpp's RPC tensor cache is not cleared by Remove (documented).

# Hermes scan of 2026-12-01: the 8 open findings (2026-12-02, branch fix/hermes-scan-bugs-8)

The scanner re-lists an open finding without rewriting its text, so each was checked against `63760dd` first:
four were fully present, three partly fixed by earlier PRs with a specific gap left, one already fixed except for
a crash window. One worker per finding in its own worktree; reviewed, proof re-run and squashed to one commit each.
Baseline on `63760dd`: 774 passed.

- [x] 4 `replay-refunds-already-forfeited-step-e8c2` (1b1f808): earnings held step by step (`held_steps`); a check
      without a verdict takes back its own step once; open holds rebuilt at the first start
- [x] 7 `late-replay-drops-independent-checkpoints-3f90` (ddf678e): checkpoints record epoch and parent; a rejection
      drops only what rests on the rejected step
- [x] 6 `restart-discards-completed-job-replays-6d92` (987c8f9): a replay queued before a restart reads the model
      profile when it needs it and stays queued until then
- [x] 5 `replay-transfer-failure-erases-earnings-b83f` (4fc834e): the bundle upload is retried for as long as the
      coordinator waits (`VerifyFetch.wait_s`); "unreachable" is told apart from "not held"
- [x] 8 `stale-catalog-can-delete-model-from-wrong-pool-6376` (a1755ba): pools have an identity; model changes name
      the pool, copy and status they were pressed on and are refused (409) when the list is out of date; the shell sends
      a change only to the address its list was read from (`X-Compute-List-From`, labelled from
      `X-Compute-Read-From`), which also protects older pools
- [x] 2 `recovery-reuses-rejected-checkpoint-c8b0` (fccdb5b): the rewind is written with the verdict (`rewinds`)
      and applied before any epoch starts
- [x] 1 `fabricated-training-flop-payout-0003` (4ab5284): a step is billed by what its rows cost; one sampled step
      per node and epoch where another Mac can check; strikes count across a job's epochs; a node that ends its
      own epoch is not paid for the steps after the last checkpoint
- [x] 3 `evicted-bundles-forfeit-honest-earnings-c6e7` (37f91a3): no cap on kept steps, memory when the disk is
      full, a stdin thread in the worker, the fetch wait starts at the agent's acknowledgement, a Mac back after
      its reconnect window is asked again
- [x] Docs: `verification.py` module docstring, the payout table in `docs/troubleshooting.md`, README step 5
- [x] Full suite on the merged branch; `~/.slashcompute` listed before and after
- [x] 8 in a real browser, before and after, on scratch pools with their own homes and ports (never the real app)

## Review (2026-12-02)

- 8 commits on `fix/hermes-scan-bugs-8`, one per finding. Full suite on `37f91a3`: 890 passed, 0 failed (774 on
  `63760dd`). `~/.slashcompute` was listed before and after every run and never changed.
- Every fix has regression tests that fail on its base commit; the proof was run again for each branch at merge
  (8, 11, 5, 7, 12, 13, 11 and 16 failing tests for 4, 7, 6, 5, 8, 2, 1 and 3).
- Six of the eight met in `coordinator/verification.py`. Three joins were made by hand: `_not_delivered` (2 decides
  the strike before the verdict so the rewind is written with it; 1 counts strikes across a job's epochs); the
  detail of a refusal after a node left (1 reads it, 3 writes it: one constant, `LEFT_DETAIL`); two test helpers
  both named `_restart` (6's was renamed, 7's hid the bug 6 fixes).
- The bundle file of 3 is written without MLX. A test that reads every accepted type back with MLX found two
  defects in the first version (a float64 entry MLX cannot read, a scalar saved with shape `(1,)`).
- 8 was checked in a real browser three times, before and after, by a checker that had not written it. It found
  two holes no test had: a change pressed on a stale list reached a pool on an older /compute, which ignores
  `seen`; and a list read from one pool could be labelled with another pool's address. Both are fixed in the
  commit of 8 (the shell refuses, and the list is labelled from the read) and were replayed.
- Not done here: no run on real hardware. Known gaps are in the PR text; the main ones: an older pool that takes
  over the same address while a Remove question is open still deletes by name; a bundle lost after its report
  was read still costs a refusal; a Stop before the drawn step is paid unsampled.
- Noticed, not fixed: chain-check failures have no consequence; the terms text is not cleared on a pool change;
  `on_checkpoint_upload` accepts a step the stage never reported; `tests/test_transport.py` now and then leaves a
  connection for the garbage collector (a warning under the next test).
