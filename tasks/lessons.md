# Lessons

- Fetch remote refs and compare app branches before reviewing the latest GitHub code; the repository's default branch can lag main. State the exact reviewed commit.
- When restricting private training endpoints, preserve authenticated assigned-agent data transfers, including sandboxed subprocesses.
- Test helpers must isolate every default path (status, state, downloads, models), not only when a test opts in;
  check ~/.slashcompute for files changed by a test run.
- Cached renders (renderOnce) must key on everything their markup reads, including empty-state text.
- On macOS, Python 3.13 skips .pth files with the UF_HIDDEN flag; a venv under a dot-directory (.claude/worktrees) can get it, so the editable install silently vanishes for subprocesses ("No module named slashcompute"). Fix: `chflags nohidden .venv/lib/python3.13/site-packages/*.pth`.
- Parallel fixer agents: worktrees start from the default branch, not the integration branch; tell them the exact tip to reset to.
- Never resolve source conflicts by keeping both sides; a "union" is only safe when each side adds whole new top-level functions. Merge tests by function blocks and check imports.
- Many agents running test suites at once overload the machine (load ~127 on 10 cores) and make timing tests flaky; have fixers run only related tests and run the full suite once at the end.
- Stress concurrency code in a loop (hundreds of runs) before trusting it; a single passing run of the resilient link hid a 1-in-25 hang.
- Don't rely on the peer's RST: macOS can ignore it under zero-window and only notice at the next persist probe (~5 s). Bound retransmission (TCP_RXT_CONNDROPTIME / TCP_USER_TIMEOUT) and abort a link once its read side ends.
- `mx.save_safetensors` appends `.safetensors` to a path that lacks it; temp files for atomic writes must keep the extension.
- Network drops are usually silent: a reconnect grace window must also cover missed heartbeats, not just socket closes.
- Never await long I/O (a model download) inside a message loop: everything queued behind it, cancels
  included, goes unread. Run it as a task, and as a child process when it must be stoppable.
- Free a remote resource only once the remote side confirms it let go (with a bounded fallback); freeing
  it on our own decision sent new jobs to a Mac still busy with the cancelled one.
- A fix counts once it is proven in the app the user runs: rebuild and reinstall it, diff the installed
  package against src, and make sure the window can't keep serving a cached app.js.
- Start from the user's own logs and databases (`~/.slashcompute/logs`, `sqlite3 -readonly
  coordinator.db`): they showed the real cause where earlier fixes guessed.
- Dublin_Hacx holds several generations of the project side by side (the Splitnet root repo, archived copies,
  and the live SlashCompute checkouts). Before fixing a reported UI bug, grep the quoted button text across
  the folder and check which bundle is installed: a whole session went into the outdated Splitnet UI first.
- A verification shell built from `Launcher(home=<scratch>)` still dials the REAL coordinator on :8765
  (host mode defaults to this Mac's LAN ip + the default port). Set `SLASHCOMPUTE_COORDINATOR_PORT` to an
  unused port, start an isolated coordinator there with `--no-mdns`, and never press Start/Connect/Find on
  LAN in a shell whose coordinator port you haven't checked.
- Don't pin a view's height to the viewport (`height: calc(100dvh - …)` + `minmax(0,1fr)` rows + a
  `margin-top:auto` button): the row becomes "whatever is left", and the button leaves the card on short
  windows or sits hundreds of pixels below the content on tall ones. Let cards size to content and scroll.
- `psutil.net_connections()` raises AccessDenied for a normal user on macOS; iterate processes and call
  `proc.net_connections()` per process (with an `lsof` fallback) instead.
- pywebview 6.2 on macOS ignores `storage_path`: WKWebView cookies live in the shared default store for
  every home on the Mac. Identify the caller server-side (stored Bearer token), never by the cookie.
- Never call a lock-taking or file-reading launcher method directly inside an `async def` handler: while
  `/api/start` holds the lock the whole shell (polls, static files, chat SSE) froze. `asyncio.to_thread`.
- Under `.claude/worktrees` the venv's `.pth` files come back with the macOS hidden flag after every
  `uv run` sync, and Python 3.13 skips hidden `.pth` files. Run tests as
  `PYTHONPATH=src uv run --no-sync pytest …` and start servers with `PYTHONPATH=src`.
- To stop tasks that use httpx/anyio, cancel until they are really done: anyio can swallow a native cancel
  that lands while it opens a connection, and a loop that survives one cancel keeps a node alive forever.
- A node's advertised files must follow the disk (rescan when a model folder changes): a GGUF trashed by
  hand stayed advertised, so the planner kept picking that head and every load failed.
- On a host Mac the coordinator's upload folder is the node's download folder. Anything that deletes there
  must know who owns the file (a record of what each pool sent); never delete by name alone.
- Before fixing bugs a scanner reported, check which repo and commit it scanned (`git ls-remote`): the
  worktree was 138 commits behind SlashComputeFinished main, with both bugs already half-fixed upstream.
- `Database.save()` is `session.merge` of the whole row. Never use it on a row read for a request that
  another request can change meanwhile (users above all): it writes back every column as it was read.
  Use `Database.update(model, key, **columns)`.
- Money that depends on a check must not move before the check can happen: hold it, then release or
  return it. A flag nothing reads (`disputed`) is not a consequence.
- When a check can end in "the other side did not answer", decide what that costs: an error that is free
  is the cheapest way to never be checked.
- Google blocks its sign-in page in embedded web views (WKWebView): a desktop app must use the system
  browser with a loopback redirect. All pools share one client ID, so bind each ID token to its pool with
  a nonce the pool issues.
- A rule of the form "X is excused when the node's stage has stopped" is a rule the node controls: it
  decides when its stage stops. Excuse only what the other side cannot bring about, and where an honest
  node could not comply (bundles gone by the time they are asked for), fix that on its side first.
- "Sent before the acknowledgement" only orders two messages on one live connection. On a resumed
  session the Welcome's `last_seq` arrives before the messages the peer held back: never treat it as
  an acknowledgement of anything that those messages may still refer to.
- A destructive migration must check that what replaces the thing it removes is usable (sessions were
  deleted on pools with no Google client ID, so nobody could sign in), and keep what it removes.
- A result that arrives late must be checked against what the user did meanwhile at the moment it is
  stored, under the same lock as the user's action (the sign-in callback against sign-out).
- A default argument (`timeout=LEAVE_FLUSH_S`) is bound when the function is defined: a test that
  patches the constant changes nothing. Read the module value inside the function.
- Before reviewing or changing anything in a fresh worktree (a design critique counts), run
  `git fetch finished && git rev-list --count HEAD..finished/main`: this one was 151 commits behind, so the
  critique scored a UI with a tab and a sign-in form that no longer exist, and the fix had to be redone.
- A consequence written in another transaction than its verdict is lost by a stop between the two (the rewind
  after a failed check). Write the intent with the verdict and apply it at the next start, idempotently.
- Settling a check the moment a node disconnects punishes what the node could still do after it reconnects.
  Leave the check open until the longest an honest node can need, and say what that is in one place
  (`_fetch_due`).
- A rule that reads a free-text detail (`r.detail != LEFT_DETAIL`) breaks when another fix writes a second
  wording for the same case. Use one constant in every writer, and test the rule through the path that writes it.
- A file format written by hand needs a test that reads it back with the reader the other side uses, for every
  type the writer accepts and for a scalar: the dtype table listed float64, which MLX cannot read, and
  `np.ascontiguousarray` turned a scalar into shape `(1,)`.
- A change to a list that the page shows must name what it was pressed on (pool, copy, status), and the server
  refuses it when that is no longer true. A page that only checks its own state deletes from the wrong pool.
- Bill from what the coordinator can work out itself (the rows of the batch), not from a ceiling plus the node's
  word. A cap that is 30 to 75 times the real cost is a price list for lying.
- A count that starts again with every epoch is a count the node resets: it ends its own epoch whenever it likes.
- A check on the server cannot protect a server that predates it. When old and new pools mix, the party that is
  always the page's own version (the shell) has to refuse, before anything is forwarded.
- Label what is on screen with where it was read from, as the reader of it reports, not with where the page
  believes it points: the page's belief is a poll old. And have a second person try the real page; both holes
  in the model-list fix passed its own tests.
