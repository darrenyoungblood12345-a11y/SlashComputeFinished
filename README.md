# /compute

Pooling engine: pipeline-parallel LoRA fine-tunes across Apple Silicon Macs on a LAN. Contributors run a headless agent; one coordinator schedules stages, records usage, and checks work.

Accounts are Google accounts, with credits kept per pool; see [docs/google-sign-in.md](docs/google-sign-in.md) for how sign-in works and how to set it up.

## Install

[Full .dmg File is Here.](https://drive.google.com/open?id=1lpUIbXkPRyN-sXPkNIsoMFWbBo1BreIu)

## Public-pool access

With `SLASHCOMPUTE_PUBLIC_POOL=1`, only a job's owner or an administrator can cancel it or download its output adapter. Dataset and checkpoint downloads also allow authenticated contributors currently assigned to that job. Checkpoint uploads and verification transfers require the matching assignment. Agents use `--session-token` (or `SLASHCOMPUTE_SESSION`) for both registration and HTTP transfers, including sandboxed workers.

Public users submit training datasets through `POST /jobs/upload` (the app's Usage form). Submitting coordinator-local dataset paths through `POST /jobs` is restricted to administrators. Temporary uploads are removed after submission, and rejected reservations discard their dataset copies.

Each account gets a one-time welcome credit of 1 PFLOP (1e15 FLOPs) when it first signs in with Google; set `SLASHCOMPUTE_WELCOME_FLOPS` on the coordinator to change it, or `0` to disable.

Changing the pool address or signing in or out restarts the training agent after it drains (the app says "Restarting" until the new agent is up). A new GPU share or memory limit applies the next time you start contributing. Existing agents without saved argument metadata rejoin once after upgrading.


## How a job runs

1. Agents register, pass a short GPU canary, and heartbeat.
2. The coordinator splits the model by layer, sized to each Mac's contributed memory.
3. Each Mac downloads the model the first time. The job card shows the progress, and cancelling stops the download at once. A Mac whose job was cancelled gets new work only after its agent confirms it stopped.
4. Neighbouring stages open a TCP link and run a GPipe LoRA step: activations forward, gradients back.
5. Each step is metered (FLOPs, memory, time) and charged to the job, at no more than what its rows cost (the coordinator draws them from the dataset as the Mac does). The Mac that ran it is paid once the epoch has ended and the steps sampled from it, at least one per Mac and epoch when another Mac can check it (also in an epoch that ends because the job's budget ran out), have been replayed by another Mac; a replay that fails returns that Mac's share of the epoch to the job and takes the job back to a checkpoint from before the rejected step. A Mac that ends its own epoch is not paid for the steps after the last checkpoint, which the job runs again; a stage that stops because the coordinator could not store its checkpoint costs no Mac its pay. A Mac keeps what a replay needs until it is no longer wanted, through reconnects too, and tries an upload that does not get through again until the coordinator stops waiting, so a sampled step it does not hand over costs it the epoch so far (a bundle the coordinator itself could not store costs the Mac only that unchecked step); a step it loses before its report has been read is simply not reported, and not paid. What it keeps is limited (`SLASHCOMPUTE_VERIFY_KEEP_*`): when the coordinator's acknowledgements fall too far behind, its stage waits for them instead of filling the Mac.
6. `stop` drains after the current step; a crash resumes from the last complete checkpoint.

Something stuck or unclear? See [docs/troubleshooting.md](docs/troubleshooting.md).

## When the network drops

- **Between stages:** peer links use TCP keepalive and time out instead of waiting forever. A dropped link redials and resends the activations or gradients the other stage missed, so a short outage doesn't restart the job. A neighbour that stays silent for `SLASHCOMPUTE_PEER_TIMEOUT_S` (600 s) fails the stage, and the job resumes from its last checkpoint.
- **Between an agent and the coordinator:** both sides number their control messages and resend whatever wasn't acknowledged. An agent that drops off (or stops heartbeating) and returns within `SLASHCOMPUTE_RECONNECT_GRACE_S` (60 s) keeps its stage. Agents and coordinators from before this change keep the old behaviour with each other.
- **Backstop:** a running job that reports no step for `SLASHCOMPUTE_STALL_TIMEOUT_S` (1800 s) restarts from its last checkpoint.
