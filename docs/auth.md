# Inbound authentication and capabilities

Inbound authentication is off by default. Without static or identity-service
authentication configuration, requests without a bound native account session
receive an implicit `local` principal with the `local` scope and all capabilities.
Existing local deployments retain their authentication default.

## Native browser accounts

Starting native account sign-in binds the initiating browser with a host-only,
HttpOnly, SameSite=Strict `dinkster_account` cookie (Secure on HTTPS). The random
capability exists only in engine memory and the cookie, not in workflow data,
URLs or browser-readable storage. Account-status polling cannot acquire it.
The engine obtains the subject from authenticated `/userinfo` at its configured
identity issuer; it never trusts a browser-supplied subject or the project gateway
token. Older sessions lacking `openid` retain local identity.

The account subject replaces only the initiating principal's identity. Its
existing installation grants and operator/agent restrictions are not elevated;
explicit Bearer credentials retain their own principals and grants. Requests
using the account cookie reject foreign Origin and cross-site fetches. Account
mutations also enforce this rule before starting native consent.

Sign-out, native-session replacement, expiry and engine restart revoke the
binding. Invalid cookies refuse ordinary requests; account status and sign-in/out
controls remain available to recover without granting account authority. WebSocket
tickets carry the binding revision, and live authorization checks withdraw grants
when that binding ends. `/api/account` exposes only a non-secret
`principalRevision` for dropping client account-bound caches.

## Static credentials

Pass `--auth PATH` to accept v1 static Bearer credentials. The conventional
operator-managed location is `<library-root>/auth.toml`, beside `memory.toml`,
but the file is loaded only when explicitly named. It is
not a runtime setting and neither tokens nor the file contents appear in
`/api/settings`, API responses, or logs. Missing, malformed, or semantically
invalid files refuse startup.

## File format

The file is strict TOML with version 1 and one or more token entries:

```toml
version = 1

[[tokens]]
token = "replace-with-an-operator-generated-secret"
principalId = "alice"
[tokens.grants]
personal = ["jobs:submit", "jobs:read", "jobs:cancel", "assets:read"]
team = ["history:read", "sessions:read", "sessions:write"]
```

Top-level keys, token-entry keys, and capability names are closed. Tokens use
the standard ASCII Bearer token character set; principal ids must be non-empty
and trimmed; scope names must be non-empty and whitespace-free. Duplicate
tokens, duplicate capabilities, empty token arrays, and unknown capabilities
are startup errors.

## Identity-service tokens

Configure all three identity values together:

```sh
dinkster-serve \
  --identity-jwks-url https://identity.example/.well-known/jwks.json \
  --identity-issuer https://identity.example \
  --identity-audience dinkster-session
```

The equivalent environment variables are `DINKSTER_IDENTITY_JWKS_URL`,
`DINKSTER_IDENTITY_ISSUER`, and `DINKSTER_IDENTITY_AUDIENCE`. The JWKS URL ends in
`/.well-known/jwks.json`; the issuer is the identity service's
`PUBLIC_BASE_URL` without a trailing slash; and the audience exactly matches
the token mint request. Missing one of the three values refuses startup.

Clients mint a short-lived credential with their identity session cookie, then
present the returned access token to Dinkster:

```http
POST /v1/tokens
Content-Type: application/json
Cookie: <identity session>

{"audience":"dinkster-session","contexts":["project:019..."]}
```

The identity service compiles current roles into the signed `grants` claim.
Dinkster verifies the token through one long-lived `TokenVerifier` and passes the
verified principal id, grants, and principal kind into its normal capability and
agent-permission checks. Because every account administers its own Personal
Project, `settings:write`, `principals:manage` and `secrets:use` count only in
the scope named by `--identity-owner-scope` (for example `project:019...`), the
identity project or organization the engine belongs to; without it no identity
token administers the engine or uses its deployment secrets. Dinkster never
derives grants from organization, billing-account, project, or local role data.

When `--auth` and identity-service configuration are both present, static
credentials are tried first and identity-service JWTs second. A failed static
lookup falls through to JWT verification. The shared identity verifier keeps
its JWKS cache, refresh lock, unknown-key throttle, and stale-while-error state
across requests.

## Durable delegations and user sessions

Human users mint scoped agent credentials through `POST /api/auth/delegations`.
The server persists only credential hashes and delegation metadata in
the library's `records.sqlite` through the library helper, with the
permission switches. Tokens
have no default expiry and survive restart; optional `expiresInSeconds` is
independent of the minting JWT's expiry. Revocation is persisted. Unrevoked
records are capped transactionally at 32 per owner and 4096 overall.
A delegation minted with a `sessionId` reaches only routes whose declared path
model carries that session (`sessionId`), plus `POST /api/auth/ws-ticket`;
every other route answers 403 `{"error":"delegation-session-required"}`.

Minting needs sign-in: without `--auth` or an identity service every local
caller already has full access, so `POST /api/auth/delegations` returns 403
`{"error":"sign-in-required"}`.

A delegation acts with its owner's current grants, minus `principals:manage`,
for as long as the owner holds authority. Each record keeps how the owner
signed in when it was minted:

- A static `--auth` credential holds authority at any time. If a later start
  no longer configures that principal, agent requests return 403
  `{"error":"delegation-owner-unknown"}`.
- A native account holds authority while that account is signed in on this
  engine. The browser sign-in lives in memory, so signing out or a restart
  suspends its agents until the account signs in again.
- An identity-service JWT holds authority until the expiry of the last JWT the
  owner presented to this engine. That record is kept in memory, so after a
  restart the owner's next request resumes its agents. A fresher JWT also
  replaces the owner's role ceiling with its grants.

The `agent-presence-seconds` runtime setting (default unset) adds one more
condition: the owner must have sent an authenticated request within that many
seconds. Agent traffic and merely keeping a socket open do not count.

While the owner holds no authority, agent HTTP requests return 403 with
`{"error":"user-session-required"}`; both collab and job-event sockets close
with code 1008 and the same reason within the one-second authorization recheck.
The owner's next qualifying request reactivates the same unrevoked delegation.
Permission, role and revocation refusals remain definitive. Auth-off local
agents send `X-Dinkster-Actor-Kind: agent` and need no delegation; they act as
the built-in agent `agent:local`, owned by `local`.

### Who an agent is, and whose authority it uses

Each delegation is its own principal, `agent:<delegationId>`, and its owner is
the human who minted it. Each owner also has one built-in agent, for an agent
that says so on the owner's own requests (`X-Dinkster-Actor-Kind: agent`, or a
socket ticket minted that way): `agent:local` for the local operator and
`agent:built-in:<ownerId>` for a signed-in account. No two owners share an
agent id, and principal ids starting with `agent:` are reserved for these: a
static `--auth` principal named that way is refused at startup, and an
identity-service JWT or native account whose subject starts with it is not
signed in. What the
agent does is recorded and owned under the agent's id: collaboration ops and
actor bindings, job and history attribution (`submittedBy.principalId`),
generation sessions it may continue, uploads and asset cursors. An agent
cannot bind or write through an actor its owner or another agent holds.

Whose authority it draws on is its owner's: session roles and ACLs (a session
an agent creates is owned by its owner), secrets, model-license approvals,
machine-trust approvals, job-key admission (an agent and its owner resubmit the
same job key as one submitter), and rate limits. The collaboration op and
presence limiters charge an owner's bucket for its agents' traffic, plus a
half-rate bucket per agent, and the pack-function and lookup call budgets
(8 under way, 60 per minute) are per owner, so adding agents (up to 32 per
owner) never raises an owner's total. An owner may close a generation session
its agent opened.

Each agent has its own permission switches (`edit`, `execute`, `read`,
`assets`, `settings`, `queue`, `operate`, `share`). A new agent starts with
`settings`, `queue`, `operate` and `share` off and the rest on. Its owner may turn any of them on
or off for that one agent. An agent starts from its owner's own row, which
holds the switches for all of that owner's agents, and its own row overrides
them. `GET /api/principals` lists the caller's agents, including its built-in
agent (and, without sign-in, the local built-in agent for an operator), with
`ownerId` and `displayName`; the caller changes them through
`PUT /api/principals/{principalId}/permissions`. An agent never changes
switches. Revoking a delegation removes its agent's row; an expired delegation
keeps its row until its owner revokes it.

Routes declared `operator` administer the whole engine (mounts, model
downloads and locations, storage cleanup, account projects) and need an
operator: a person with `settings:write`. `operate` grants no capability of its
own; it lets an agent pass that check while its owner is an operator, and the
route's capability still has to come through the agent's other switches. Routes
declared `personOnly` in the route catalog refuse every agent with 403
`{"error":"person-required"}`, whatever its switches: changing secrets and
machine trust, answering security questions, and signing in to or out of an
account or Hugging Face. Accepting model licenses is an operator route: an
agent with `operate` (and `settings`) may do it, and the license rules record
the acceptance under the agent's id with its owner (`changedBy`). `principals:manage` is the
one capability no switch covers, so changing switches and minting delegations
also stay with people.

See [collaboration integration](collaboration-integration.md#delegated-agents)
for client credentials, actor attribution and refusal recovery.

## HTTP and WebSocket authorization

Send the credential as `Authorization: Bearer <token>`. With auth enabled,
every `/api` route except `/api/health` requires a valid Bearer credential. The
`/memory`, `/cache`, and peer `/assets` coordination routes are protected too.
The `/api/events` and session-events WebSockets are authenticated and
capability-checked before the HTTP upgrade, so a rejected handshake is an HTTP
401 or 403 rather than a socket that opens and then closes.

Authentication failures return:

```json
{
  "error": "authentication-required",
  "message": "a valid Bearer credential is required"
}
```

with status 401 and `WWW-Authenticate: Bearer`. Authorization failures return:

```json
{
  "error": "capability-required",
  "capability": "jobs:read",
  "message": "this route requires jobs:read"
}
```

with status 403. Neither shape contains a credential.

A matched route omitted from the capability matrix fails closed with status
403, `error: "authorization-policy-missing"`, and no handler execution. Normal
router-generated 404 and 405 responses remain available after authentication.

## Capability route matrix

| Capability | Routes |
| --- | --- |
| `jobs:submit` | `POST /api/jobs` |
| `jobs:read` | job status/event replay, `/api/values`, `/api/events`, and run journals |
| `jobs:cancel` | job `DELETE` routes, keyed or by `jobRef`, and history `DELETE` routes (one run or a filtered clear) |
| `history:read` | history list and record reads |
| `assets:read` | asset/library/mount reads, `POST /api/assets/guess`, `POST /api/models/presence`, and peer `/assets` reads |
| `assets:write` | asset upload, library/mount/source mutations |
| `settings:read` | settings reads and `GET /api/install/activation` |
| `settings:write` | settings writes, install activation, and dev pack reload/removal |
| `sessions:read` | session GET and session WebSocket routes |
| `sessions:write` | session create, op, snapshot, and close routes |
| `sessions:share` | replace a session's sharing policy (owner role required, independent of editing) |
| `queue:control` | queue idle, pause, and resume |
| `memory:read` | all `/memory` routes, including shed and lease mutation; v1 has no separate memory control verb |
| `cache:read` | all `/cache` routes, including trim; v1 has no separate cache control verb |

Catalog GETs require authentication but no capability: `/api/nodes`,
`/api/workers`, `/api/extensions/snapshot`, choices, composition, templates,
pack icons/blueprints/template bodies, and diagnostics.
`/api/health` remains unauthenticated for ingress probes.

`settings:write` composes with `--allow-settings-changes`: the capability says
which principals may attempt a write, while the CLI grant says which categories
the operator made writable at all. A principal without `settings:write` gets
the RBAC 403. A principal with it still sees the existing
`settings-changes-disabled` response and `writable: false` metadata for an
ungranted category.

## Resource scope binding

A principal carries an immutable mapping from scope to capability set. The
coarse middleware admits a route when any scope grants its capability; resource
handlers then enforce the selected or stamped scope.

`POST /api/jobs` accepts optional body field `scope` and the ComfyUI-compatible
prompt route accepts optional header `X-Dinkster-Scope`. Scope names are non-empty
and whitespace-free. An explicit scope must grant `jobs:submit`; otherwise the
server returns the normal `capability-required` 403 with additive `scope`. When
scope is omitted, exactly one granting scope is selected automatically. More
than one returns status 400 with `error: "scope-required"`, the capability, and
the candidate `scopes`. Accepted jobs are stamped with scope and principal id;
job responses always include `scope`, and durable history includes both `scope`
and `principalId`.

Job lists are the union of scopes granting `jobs:read`. Status, event replay,
values, and cancellation hide jobs outside the principal's readable scope with
the existing no-such-job 404 shape. Cancellation additionally requires
`jobs:cancel` in that job's scope and uses the same 404 posture. Job-attributable
WebSocket events are filtered by that rule; instance events still reach every
principal admitted to the stream.

History retains its `?scope=` filter. With auth enabled, omission selects the
sole `history:read` scope (`jobs:cancel` for deletes) and is a `scope-required`
400 when several qualify. An
explicit unauthorized scope behaves like an unknown scope: lists are empty and
single-record routes return the existing 404. Auth-off history keeps the
existing explicit `scope=local` contract.

Session creation accepts optional `scope` with the same unique-or-explicit rule
for `sessions:write`. Lists return the union of `sessions:read` scopes. Every
per-session read or write checks the stored session scope and hides unauthorized
sessions with the existing no-such-session 404.

## Browser WebSocket tickets

Browsers cannot attach `Authorization` to a WebSocket upgrade. An authenticated
client can therefore `POST /api/auth/ws-ticket`; this route requires identity
but no capability and returns:

```json
{"ticket": "opaque-single-use-value", "expiresInSeconds": 30}
```

The opaque ticket is held only in process, expires against a monotonic clock,
and is consumed at the first upgrade attempt. Only WebSocket routes declared
with `socket_ticket=True` accept it as `?ticket=`: `/api/events` and
`/api/sessions/{sessionId}/events`, marked `"socketTicket": true` in the route
catalog. Unknown, expired, or
reused tickets receive the standard 401 before upgrade. Plain HTTP routes never
accept tickets. Bearer header authentication remains supported for non-browser
WebSocket clients. Long-lived Bearer credentials must never be placed in URLs;
neither tickets nor Bearer values are echoed in errors or application logs.

The server consumes an injected authenticator protocol and stores the resolved
Principal only on the aiohttp request. There is no process-global current-user
state.
