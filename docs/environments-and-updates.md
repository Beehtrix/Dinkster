# Environments and updates

How Dinkster ships Python environments, updates engine code without rebuilding
them, keeps packs with extra dependencies from breaking the engine, and lets a
user restore earlier software. Dinkster owns all of it; Dinkster Desktop is a
client that adds platform installers, the Electron shell updater, and window
management. Nothing described here is Desktop-only: `dinkster-env` gives a
user without Desktop the same snapshots, channels, and restore from the
command line. Developers who change Dinkster itself work from a checkout
([install.md](install.md)) and use none of this.

Apple Silicon macOS 14+ is supported with the `mac-arm64` base and MPS.
The native tools ZIP supplies Python and uv independently of the host.
The arm64 Desktop app is unsigned; Gatekeeper may require right-click Open
or removal of `com.apple.quarantine` from the verified app. Apple signing and
notarization are separate work in
[Apple signing](https://github.com/Kosinkadink/comfy-vibe-station/issues/501),
not a dependency of engine setup or updates. Intel Macs and CUDA on macOS
are not supported. See [installation](install.md#apple-silicon-macos).

## Public listener configuration

Managed engines default to HTTP on IPv4 loopback `127.0.0.1`. With every
environment engine stopped, use `dinkster-env --root /absolute/environment listener`
to replace the saved listener settings in the existing `environment.json`:

```bash
dinkster-env --root /absolute/environment listener \
  --address 192.168.1.10 --address fd00::10 \
  --allow-host engine.example \
  --allow-origin https://frontend.example \
  --tls-certificate /absolute/server-chain.pem \
  --tls-key /absolute/server-key.pem --yes --json
```

Without `--yes`, the command validates and prints the plan without changing
the environment. Every invocation replaces the whole listener configuration;
`listener --yes` restores loopback HTTP and clears additional Hosts/origins
and TLS paths. This does not change the assigned port. Start normally with
`dinkster-env --root /absolute/environment start --yes`; settings also apply to
managed update and recovery launches.

Addresses must be distinct, canonical numeric IPv4/IPv6 interface addresses.
Wildcards (`0.0.0.0`, `::`), multicast, and DNS bind names are rejected to
avoid unintended interface exposure. IPv6 sockets are IPv6-only. All
addresses use the assigned port; one unavailable address fails the entire
launch rather than leaving a partial listener. The first address supplies
the reported URL. The engine behind the supervisor remains on loopback.

TLS requires both files and an unencrypted private key for unattended startup.
The certificate file contains the server certificate and any intermediate
chain; its names must cover the public hostname clients
use. Clients must trust its issuing CA (or explicitly trust a self-signed
certificate). HTTPS is the only public protocol when TLS is configured:
there is no cleartext fallback. Missing, unreadable, or mismatched TLS files
fail startup. Native lifecycle clients use the private process-state directory,
so public authentication and Locked do not prevent local startup and cleanup.
For an older running supervisor, the client trusts the configured certificate
rather than requiring its DNS names to include the numeric interface address.
Certificate paths, not private key contents, are saved in environment settings.

Additional HTTP Host names and cross-origin browser clients must be listed
explicitly. Allowed origins are exact HTTP(S) origins without a trailing
slash; wildcard origins are not accepted. Unlisted Hosts receive 421 and
unlisted browser origins receive 403, including WebSocket handshakes.
Allowed origins do not bypass engine authentication or authorize supervisor
shutdown. HTTPS encrypts traffic; it does not itself grant access. Configure
engine authentication and network/firewall access appropriately before
exposing an engine outside a trusted network.

## Upload size limits

Engines enforce upload size limits by default. With every environment engine
stopped, lower the limits in the managed configuration:

```bash
dinkster-env --root /absolute/environment uploads \
  --generic 8388608 --image 33554432 --audio 67108864 \
  --video 134217728 --model3d 134217728 --yes --json
```

Without `--yes`, this validates and prints the plan without saving. Each
invocation replaces the complete override policy; omitted kinds use their
defaults. `uploads --yes` restores the default ceilings with no overrides.
`uploads --no-upload-size-limit --yes` enables the "No upload size limit"
setting, retaining saved lower limits. That setting is off by default;
an absent or null `uploadLimits` keeps the defaults for remote browsers. Existing saved
override maps stay enabled with their values unless the setting is explicitly
enabled. Settings apply on the next managed start and survive restart, update
and recovery launches. Standalone engines disable ceilings only with
`dinkster-serve --no-upload-size-limit`.

The generic cap covers anonymous assets, named file imports and transfers.
Classified media imports use their own image, audio, video or model3d cap,
not the generic cap. Default ceilings are 16 MiB generic, 256 MiB image and
1 GiB for each other media kind and latents. Values must be positive integer
byte counts. A saved request above a transport/media ceiling is clamped to
that ceiling; it does not raise it. Codec, decoded-size, digest, content-kind and authentication
checks still apply, including when size limits are off. Latent uploads reserve
disk headroom as they stream; image-document decoding retains its separate
working-set budgets.

An operator-authorized native file import and a browser that proves access to
the engine's private loopback listener omit default upload caps, but still obey
saved per-kind caps. The browser sends the original File as a streaming body;
codec, authentication, session, kind and destination checks are unchanged.
When proof is unavailable, normal caps apply. Forwarding the private proof
listener (for example through SSH or TCP), or providing an arbitrary loopback
relay on the engine host, makes its far end count as local. Operators who do
that can save per-kind caps to limit every browser. Trusted frontend origins
come only from owned listeners or `dinkster-serve --trusted-upload-origin`,
not from API CORS grants or request headers.

`GET /api/assets/upload-limits` returns null when size limits are off, or
effective byte caps as an object with keys `generic`, `media/image`, `media/audio`, `media/video` and
`media/model3d`, plus `data/latent`. With same-computer proof, absent kinds have
no size cap and present kinds are saved caps. The same policy is reported as
`dinkster.uploadLimits` in `/api/nodes`. Clients should read the running engine's
policy rather than infer limits from an address or label. The limits endpoint
is no-store. Both declared and unknown/chunked lengths enforce enabled caps;
an oversized upload receives 413 without publishing a partial asset.

## Vocabulary

| Term | Meaning | Where it lives |
|---|---|---|
| Engine release | Dinkster at one commit: the `dinkster`, `dinkster-api`, `dinkster-engine` and `dinkster-supervisor` wheels, constraints, dependency manifest, checksums and source archive; no official pack artifacts or third-party wheel payloads | Wheels on PyPI; non-Python artifacts and mirror copies on GitHub releases and R2; native tools publish independently |
| Lock | Dinkster's `uv.lock` pins non-base dependencies; the selected base manifest pins its owned closure; the engine manifest records the exact combined wheel identities per variant | `Kosinkadink/Dinkster` and `Dinkster-Environments` |
| Variant | One hardware target, published or user-defined | a producer row in `Dinkster-Environments`, or local `variants.toml` |
| Base bundle | A python-build-standalone interpreter plus the heavy wheels for one variant (torch, torchvision, numpy and their closure), archived and named by content hash, described by a base manifest | published by `Dinkster-Environments` or built locally in the shared store |
| Wheel store | Local directory of downloaded wheels plus the uv cache, shared by every environment on the same volume; the only package source for engine installs | `<data>/wheels/`, `<data>/uv-cache/` |
| Snapshot | One base bundle plus one engine release synced into its own directory from the wheel store; immutable once built | `<root>/builds/<n>/` |
| Pack venv | A small venv over a snapshot's interpreter holding one pack's extra dependencies | `<root>/builds/<n>/packs/<pack>/` |
| Channel | A small document naming the current engine release and base bundle by hash | `channels/<name>.json` on the mirror |
| Mirror | A host serving channel files, base bundles and engine releases: the GitHub releases, R2, or another host in the client's configured list | client configuration |
| Environment | An install root retaining software snapshots, pack installations, settings and an operation journal, bound to one channel | `<root>` |
| Project | Workflows, enabled packs and project data that run on an environment; projects share an environment by default | engine library |
| Engine | A running Dinkster server process started from an environment snapshot (or reached over the network), with the GPUs assigned to it | supervisor |
| Supervisor | The `dinkster-supervisor` process that owns the public port, starts an engine on an internal port, and proxies to it once healthy; the station form manages several installations | `packages/dinkster-supervisor` |
| workerProtocol | The version of the worker boundary protocol an engine release's `dinkster-workers` speaks; peers that ship separately compare it in the hello exchange and refuse a mismatch | `dinkster_workers.boundary.PROTOCOL_VERSION` |
| Registry | The pack registry service a project trusts for browsing, resolving and downloading packs | `dinkster-registry` |
| `dinkster-env` | The command that installs, updates, restores, moves, and checks environments; Desktop calls it | `Kosinkadink/Dinkster` |

The base bundle and the engine release change at very different rates. A bug
fix produces a new engine release of a few tens of megabytes; the base bundle
changes when Python, torch's variant index/family or another base-owned pin
moves, not for each engine release. `comfy-kitchen` and `comfy-aimdo` are
engine-side dependencies and never trigger a base publication. The producer's
per-variant manifest `replaces` list defines distribution-name ownership;
engine builders and installers do not maintain another list. That split is
the whole reason updates are cheap.

A platform without a published base is not an engine release target. Published
setup refuses an absent variant and names the variants the selected channel
actually provides. It never resolves a replacement environment automatically;
the development `--from-scratch` path remains explicitly opt-in.

## Environment tools bootstrap

The native client bootstrap has its own publication, independent of engine releases, named
`dinkster-tools-<os>-<arch>.zip` (`linux`, `windows`, `macos`; `x86_64` or
`arm64`). Its `artifacts` row in the hash-verified `dinkster.tools/1`
manifest supplies the complete archive size and SHA256. It contains only a
standalone `python/` tree with the independently versioned supervisor wheel, its locked
runtime dependency closure and pinned uv, not the engine or torch. ZIP is the
bootstrap container and does not change the base bundle's tar+zstd format.

The supervisor package version supplies the tools version. The manifest records
`repository`, source `commit`, `version`, UTC `builtAt`, the dated `label`, and
the three native `artifacts` rows (`name`, `size`, `sha256`). Publication uses
`tools/YYYY-MM-DD-<public-supervisor-version>-<manifest-hash8>/`,
`tools/index.json`, and a GitHub prerelease tagged `tools-<publication-label>`.
`SHA256SUMS` covers all ZIPs and `tools-manifest.json`.
The `Supervisor tools publication` workflow runs only when supervisor sources,
native build scripts, publication scripts or their build inputs change.
Its native jobs verify extraction and relocation without host tools. Engine
releases do not contain native tools ZIPs; tools acquisition requires the
channel's independent `tools` pointer.

`dinkster-env --root /absolute/tools-cache tools --channel nightly --mirror
https://releases.dinkster.org --yes --json` downloads the native ZIP selected by
the channel and returns its verified archive path. Without `--yes`, it only
plans and creates no cache. A channel tools pointer requires neither engine
nor base payloads; an invalid tools manifest or ZIP fails without falling back
to engine assets. Extraction and launching use the verified ZIP, not a host
package resolver.

Desktop verifies the archive bytes before safe extraction into a new owned
directory, preserving Unix executable mode bits. Internal interpreter aliases
are materialized, requiring no Windows symlink privilege. It invokes
`python/bin/python3 -I -m dinkster_supervisor.environment` (Windows
`python/python.exe`) and prepends `python/bin` (Windows `python/Scripts`) to
that child's PATH for bundled uv. Desktop performs no package installation,
resolution or fallback to a host Python/package manager.

Desktop installers bundle their platform's tools ZIP and its hash-pinned tools
manifest. The tools pin is independent of the engine being installed: the
supervisor is engine-independent, and a newer engine alone does not require new
tools. Desktop extracts into its own user-data directory keyed by the tools
archive SHA256, reuses that completed tree across launches, and retains it on
shutdown. A changed tools digest is verified and extracted before the old tree
is removed. Starting an installed engine, status, doctor and stop do not need
channel metadata or a runtime tools download; first setup and engine update
still need their engine/base payloads unless the configured mirror is local.

Development may select `DINKSTER_TOOLS_PYTHON` or `DINKSTER_ENV`, or supply
`DINKSTER_TOOLS_MANIFEST`, `DINKSTER_TOOLS_MANIFEST_SHA256` (alias
`DINKSTER_TOOLS_SHA256`) and `DINKSTER_TOOLS_RELEASE` for verified runtime
acquisition. These explicit overrides take precedence over bundled tools.
Before setup, update or catalog starts an environment command, packaged Desktop
checks the selected channel's `minimumDesktopVersion` and refuses with
`DesktopVersionTooOld` if the shell must update. A trusted channel can explicitly
select newer tools using an optional `tools` object containing the immutable
tools `manifest` location, its `sha256`, the `release` directory, and its
publication `label`. Locations
are absolute paths or credential-free HTTPS, and the selected tools ZIP must
match its tools manifest's size and hash. Without that object, bundled tools
remain the default. This does not change engine artifact selection or updates.

The native build/acquisition command and input pinning are documented in
[native environment tools](environment-tools.md).
The shared [lifecycle fixture builder](../tests/fixtures/environments/README.md)
generates the same base/engine/channel formats for CLI and Desktop
setup/update/restore comparisons without a second provisioner.

## Layout

```
<data>/                     Dinkster software store, one per volume that holds environments
  wheels/                   downloaded wheels, content-named
  uv-cache/                 UV_CACHE_DIR; uv unpacks each wheel here exactly once
  bases/<id>/               unpacked base interpreter trees

<root>/                     one environment
  environment.json          channel, variant and engine settings
  environment-id            stable environment identity, kept across software changes
  store                     path of the <data> directory this environment uses
  builds/
    1/                      interpreter + site-packages
      build.json            base id, engine release, constraints hash, variant, workerProtocol
      packs/<pack>/         pack venvs layered over this snapshot
    2/
  current                   file naming the active snapshot number
  journal/                  update operation journal, retained on failure
  library/                  models and mounts, never touched by updates
```

The tools create `environment-id` on the first managed engine start, under the
runtime acquisition lock. It contains an opaque 32-character lowercase hex ID.
Keep this file when backing up or moving an environment; software restoration
never replaces it. A corrupt or linked identity refuses startup rather than
silently giving existing projects a different environment. The engine reports
`GET /api/environment` as `{"environment":{"id":"...","snapshot":"2"}}`.
Standalone engines and older tools without a stable identity report
`{"environment":null}`. Assignment names such as `main` are not environment IDs.

The installation owner can set `"allowSettingsChanges": true` in
`environment.json` while its engines are stopped. Every managed start then
grants all engine settings categories, including starts by the always-on
process and recovery launches. Omitted or `false` grants no settings changes;
non-boolean values refuse startup. This is installation-owned authority, not
an engine setting or a loose managed-start argument. Leave it off for remote
or shared engines unless their clients should have that authority. Changing
the grant requires stopping the engine before starting it again.

Extra model-paths mappings use the existing persisted `worker-comfy-args`
setting, not another installation field. For example, the library's legacy
`settings.json` can contain
`{"worker-comfy-args":["--extra-model-paths-config","/absolute/extra_model_paths.yaml"]}`.
Managed engines import legacy settings into environment-scoped library records
and load those arguments on every start. With the owner grant enabled,
`PUT /api/settings/worker-comfy-args` edits the same persisted value. Keep the
mapping file at a path accessible to the engine's workers; the setting stores
arguments, not a copy of the YAML file.

The wheel store is shared: every environment on a volume records the same
`<data>` directory in its `store` file, so a second environment costs no second
base. An environment on another volume uses a store on that volume, because the
links that make snapshots cheap only work within one volume.

Snapshots are synced with `uv pip sync --offline --no-index --find-links
<data>/wheels` from the engine release's `constraints.txt`. uv links every
file from `uv-cache` into the snapshot (hardlinks on Windows, copy-on-write
clones on macOS and Linux; "link" below means whichever applies), so a
snapshot that differs from the previous one by a few wheels costs a few
megabytes and builds in well under a second. The interpreter is linked the
same way from `bases/<id>/`, so every snapshot holds a complete
interpreter tree and deleting any other snapshot cannot break it.

The engine environment is immutable and hash-checked. `dinkster-env doctor`
compares the active snapshot against its constraints and reports drift.
Repair re-syncs from the wheel store without network access.

The engine release and wheel do not supply official pack archives or dependency
locks. The target engine interpreter resolves the committed default ids and
minimum versions against the registry, selecting the newest version compatible
with that engine. It downloads verified BLAKE3-addressed archives and the locks
published for those exact archives and the selected base. A fresh installation
reports unavailable defaults and can start with zero packs when the registry is
offline. Updates re-resolve the installed official selection and refuse an
unavailable compatible replacement before changing the active snapshot.

Explicit paired `--catalog-lock`/`--artifacts` inputs select sources directly;
repeated `--pack-lock` inputs select their dependency records. Source admission
verifies artifact identity and claims and refuses the whole candidate on errors.
The target provisioner owns dependency schema and conflict checks; dependency
installation is offline, from verified local wheels only. Every admitted source
pack must have a dependency record, including empty closures and in-process packs.
After dependency doctor and source admission, the target interpreter runs
`dinkster-pack prepare-catalogs --generation ABS` with its in-process pack ids.
This selects only admitted snapshot sources and already-provisioned pack
interpreters; the source CLI itself does not create catalogs. Preparation errors
refuse the candidate before inventory, sealing, health and current publication.
Prepared catalogs are included in the snapshot file inventory, but remain
excluded from source artifact identities. Sealed snapshots refuse preparation.

### Environment records

`current` is the active positive decimal snapshot number followed by one
newline. `store` is the absolute data-directory path followed by one newline.
Each snapshot holds its complete interpreter under `python/`, including
`python/python.exe` on Windows or `python/bin/python3` on Linux, and retains
the engine release's `constraints.txt` beside `build.json`.

`build.json` retains the released `format: dinkster.generation/1` and
`generation` field for existing readers. These machine identifiers name a
snapshot, not a separate product concept. Its fields are:

- `generation`: positive integer matching the directory name.
- `base`: `sha256:` content identifier of the base manifest.
- `engine`: object containing `version` and the `sha256:` release identifier.
- `constraints`: `sha256:` digest of the retained constraints file.
- `variant`: portable variant name; `workerProtocol`: positive integer.
- `inProcessPacks`: optional array of pack ids, empty when omitted. These packs
  have locks under `packs/<pack>/pack-lock.json` but no venv. Their dependencies
  are staged into a fresh snapshot before its immutable file inventory.
- `files`: object mapping portable snapshot-relative paths to `sha256:`
  file digests. It covers the interpreter, installed packages and constraints,
  not `build.json` itself or the independently checked pack venvs.
  Runtime bytecode not present in this inventory is ignored by drift checks.

Writers flush pointer and journal contents before atomic replacement. JSON
objects are UTF-8, ASCII-escaped, sorted by key and newline-terminated. These
records are shared by the command-line client, Desktop and pack provisioning;
none of those clients defines a second snapshot format.

The per-user `dinkster/stores.json` lives below `LOCALAPPDATA` on Windows or
`XDG_DATA_HOME` (default `~/.local/share`) on Linux. Its format is
`dinkster.stores/1`, with `volumes` mapping decimal platform `st_dev` identities
to absolute data-directory paths. An unregistered volume defaults to
`dinkster-data` beside the environment. An explicit conflicting store, another
volume or overlapping environment/store paths is refused. A store's `projects.json`
uses `dinkster.store/1` and a sorted `projects` array of absolute environment roots.
The filename and key remain compatibility identifiers; this is not the project list.
These references are atomically updated under registry/store/environment OS locks
after confirmation and journal publication. Failed initial setup rolls back its
own metadata additions, preserving cached bytes, pre-existing settings and other
environments' references. Failed updates keep the existing environment's references
and active snapshot; they do not authorize data deletion.

## Channels

`channels/<name>.json` on the mirror:

```json
{
  "format": "dinkster.channel/1",
  "engine": {
    "version": "0.3.1",
    "release": "sha256:<engine-hex>",
    "tag": "v0.3.1",
    "locations": [
      { "type": "mirror", "path": "engine/2026-10-31-0.3.1-<hash8>/release-manifest.json" }
    ]
  },
  "base": {
    "win-cpu": {
      "id": "sha256:<base-hex>",
      "locations": [
        { "type": "mirror", "path": "base/win-cpu/2026-10-30-py3.14.10-torch2.14.1-<hash8>/manifest.json" }
      ]
    }
  },
  "tools": {
    "label": "2026-11-05-0.0.2-<tools-hash8>",
    "manifest": "https://releases.dinkster.org/tools/2026-11-05-0.0.2-<tools-hash8>/tools-manifest.json",
    "sha256": "<tools-manifest-hex>",
    "release": "https://releases.dinkster.org/tools/2026-11-05-0.0.2-<tools-hash8>"
  },
  "minimumDesktopVersion": "0.2.0",
  "signature": null
}
```

The channel names artifacts by content hash, never by "latest GitHub release".
A channel update is one small file write, so a release that was built earlier
and kept unpublished becomes live in seconds.

Each selected variant names a base id and ordered location hints. The hex
identity placeholders above stand for complete lowercase SHA-256 values;
each path's `hash8` is the first eight digits of that artifact's identity. Mirror paths
are relative to the configured mirror; an immutable GitHub location is
`{type: "github", repository, tag, asset}`. A location never overrides digest
verification. The engine id hashes the final release-manifest.json bytes,
including its trailing newline. New engine manifests carry a readable
`label: YYYY-MM-DD-<public-version>` and UTC ISO 8601 `builtAt`, not `tag`.
The manifest version, wheel filenames and label use the same public PEP 440
version without a local segment. For example, `0.0.8.dev412` uses label
`2026-11-15-0.0.8.dev412`. The full source commit remains in the manifest,
annotated development tag and wheel Source URL metadata.
Publication derives the directory `<label>-<hash8>` and the main prerelease
tag `main-<label>-<hash8>` after finalizing the bytes. Stable tags stay
`v<version>`. Old manifests with `tag` and old hash-only paths remain valid;
existing engine publications are never renamed. Base ids use the base producer's
canonical identity fields. The local channel builder validates publisher
manifests, engine payload hashes, worker protocols and effective constraints
before atomically replacing one channel file. It does not select base releases
or publish artifacts itself.

`stable` is written when a `vX.Y.Z` tag's release workflow finishes. `nightly`
names the first successfully published public development engine per UTC day
from the Git `main` branch. Later builds publish to PyPI without advancing the
channel again that day. An explicit `engine-node-declaration-preview-COMMIT`
tag publishes Nightly from that full feature-branch commit through the same
release workflow, including native tools from the same source. The commit
must be reachable from `feature/node-declaration`; the tag can replace the
API 1 main selection with API 2 and bypasses the once-per-day limit.
A `vX.Y.Z` tag at the same source subsequently promotes Stable with its own
versioned engine and tools. Feature-branch pushes alone never publish channels.
Its development number counts all reachable commits; tags never reset the
counter. Release checkouts fetch full history and tags. Both channels are served by the same client code path
and differ only in the channel file. Published-base installs do not resolve on the user's machine:
base wheels come from the base bundle, Dinkster wheels from the engine
release, and non-base third-party wheels from their locked package origins
or a configured package mirror. Every download checks its locked size and hash.
The base is shared between the channels because it rebuilds only when its
part of the lock changes.

Nightly provides development builds through the same supported install path
as Stable. The channel identifier is `nightly`; `main` is not a channel alias.
Git branch names and immutable `main-...` release tags are unchanged.

`minimumDesktopVersion` lets a channel refuse a Desktop shell too old to
drive the engine it names; the shell updates itself first.
The release workflow sets this floor to `0.2.9` in
`DINKSTER_MINIMUM_DESKTOP_VERSION`, shared by channel validation and both
publishers. Desktop 0.2.9 bundles supervisor 0.0.14.dev1155, which understands
the `environment.json` and `builds/N/build.json` layout used by Stable 0.0.16.
Raise the floor when an engine's disk layout or lifecycle protocol needs a
newer Desktop, not for every engine release. Publish the compatible Desktop
before publishing a channel that requires it. Installed environments remain
controllable offline; changing the floor gates channel selection, not their
local start, stop or readiness commands. PR finalization validates the channel
locally without publishing. After GitHub release upload,
the push-only channel job checks the selected public base manifests and GitHub
engine manifest, mirrors missing engine objects, verifies served payload hashes,
then writes the channel last with no-cache metadata. It uses the base producer's
`R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_ACCOUNT_ID`, `R2_BUCKET` and
`R2_PUBLIC_BASE_URL` settings. Before any GitHub asset upload, a read-only
R2 preflight refuses an existing engine directory with the same hash8 but
a different full identity; unavailable inventory or ambiguous partial
directories fail closed. It repeats this check before mirroring payloads.
R2 inventory credentials are therefore required for release publication.
The serialized Nightly-channel job compares the published engine commit with the
candidate through GitHub's compare API, not with the live main head. An absent
channel or an ancestor engine permits publication; the same commit verifies the
existing channel bytes without an upload. A descendant or diverged published
engine retains its channel, except the explicit declaration preview tag may
replace a signed API 1 engine with API 2. The candidate keeps its immutable payloads.

`signature` is reserved. Mirrors Dinkster operates serve documents with a
null signature, checked only by the sha256 digests they carry and by the
TLS origin. A mirror Dinkster does not operate may serve channel and base
manifest documents only when `Dinkster-Environments` signs them with an
ed25519 key whose public half ships in the client; a client configured for
such a mirror refuses an unsigned or wrongly signed document.

## Base bundles and the environments repository

`Dinkster-Environments` holds one definition per variant: the python
version, the python-build-standalone release, the torch index and CUDA tag,
and the base root pins. The published manifest's `replaces` list is the sole
ownership-by-distribution-name contract: selected wheels plus the source lock's
base-root closure, including remove-only names for other platforms.
Its build workflow:

1. Reads the lock from the named Dinkster source commit and computes interface
   names: base-owned distributions that non-base engine packages depend on for
   the target, including applicable normal and optional dependency edges.
2. Resolves binary base wheels at the producer's root pins and variant index,
   constraining only interface names to the engine lock's versions. Base-only
   CUDA closure names follow the variant index, not the development lock's
   incompatible CUDA versions. Every artifact records its exact URL, size and
   SHA-256; downloads verify those bytes. An exact engine-lock artifact match
   is lock-verified, otherwise provenance is explicitly index-verified.
3. Writes the base manifest: `format: dinkster.base/1`, variant, python
   version, every wheel with its filename, size, sha256 and source index,
   the `workerProtocol` the engine wheels in this lock declare, the minimum
   NVIDIA driver and compute capability for the CUDA tag, and
   `signature: null`. New manifests also carry `label`, UTC ISO 8601 `builtAt`,
   exact `torchVersion` and `torchIndex`, and `lockSource` with repository URL
   and the actual source checkout commit. These display fields do not affect
   the canonical base id; unchanged builds retain their original metadata.
4. Archives the interpreter and wheels as one tar stream compressed with zstd,
   byte-split strictly below 2,000,000,000 bytes per part. The manifest carries
   `archive: {"format": "tar+zstd", "parts": [...]}` with ordered filenames,
   sizes and SHA-256 hashes. The canonical identity includes the archive format,
   not its derived part rows.
5. Publishes new bases with tag `base-<variant>-<label>` and R2 directory
   `base/<variant>/<label>/`, where the label is
   `YYYY-MM-DD-py<python>-torch<torch>[-cu<family>]-<hash8>`. Existing full-id
   publications remain readable until selected by retention. New publication requires R2 inventory for
   collision checking before any upload.

Mirror convergence regenerates `base/<variant>/index.json` from bucket
manifests and matching extras, newest first with undated legacy entries last.
Rows carry `label`, full `id`, `builtAt`, `python`, `torchVersion`, `torchIndex`,
total publication `size` and bucket-relative `path`. Size includes declared
archive parts; metadata without matching extras
is omitted until convergence completes it. Retained seven-zip metadata is
listed using its historical identity and volume sizes, without restoring
seven-zip builds or installation. The index is discovery metadata, never a
verification or local cache key. A conflicting or unidentifiable hash8 fails
publication; a retry with the same full identity remains allowed.

The consumer verifies every part before streaming the ordered bytes through
`zstandard` into Python's tar data extraction filter. Relative internal symlinks
and safe permission bits are preserved; traversal, absolute paths, hardlinks,
devices and duplicate paths are refused. The manifest interpreter must run in
isolation before promotion. A missing execute bit is repaired with a warning.

The workflow compares Python, interpreter, root pins, torch index, interface
versions and compatibility metadata with the newest published base manifest,
and skips rebuilding and publication when they match. A generic development-lock
change to a base-only CUDA dependency does not override the published base.
Engine releases never trigger base publication; changes to engine-side
comfy-kitchen, comfy-aimdo or other non-base dependencies do not produce a base.
Protocol, archive, hardware or replacement-membership changes still require
compatible content identity.

### User-defined bases

A user can build a supported base without adding a published channel variant.
The [complete variants.toml example](install.md#user-defined-environment-variants)
names an exact torch version, torch index and optional extras index. Definitions
are selected from `--variants PATH`, `<environment>/variants.toml`, or
`<store>/variants.toml`, in that order. Ordinary setup uses this row to build
the base, not to resolve a checkout or opt into `--from-scratch`.

The builder reuses a verified native interpreter and resolves the custom base's
dependency closure. The result uses the published `dinkster.base/1` format,
content identity and archive verification. Its additional provenance records
`source: user-defined` and `localBuild` source-file path, definition digest,
build time, torch index and extras index. The shared store retains its manifest,
archive parts and exact wheels. Each snapshot retains its base manifest,
so labels do not depend on the definitions file remaining present or unchanged.

An engine update keeps that exact custom base and installs the new engine onto
it using verified engine wheels and effective hashed constraints, even when the
definitions file changes or disappears. Pass `update --variants PATH` explicitly
to rebuild from a definition. It does not
require a published variant with the custom name. Published exact base/wheel
alignment is unchanged; the explicit custom path checks the engine wheels'
dependency requirements against the custom base versions. A newer required
torch is reported with the present version and rebuild instructions before
changing the environment or its active snapshot. The custom index is not a reason
to reject an otherwise compatible update.

Custom snapshots use the ordinary snapshot format and activation journal,
not the checkout-local snapshot source. Selecting a rebuilt custom variant,
or selecting a published variant again, uses the same confirmed update.
Restore rebuilds the recorded software from retained inputs without resolving
new versions or rebuilding either base. Status, doctor and Desktop identify the
active base as user-defined and show its variant, torch version and index.

The optional per-variant extras index supplies base dependencies not available
from the torch index; it defaults to PyPI. Torch is bound to its requested
index. Other packages try the torch index, then the extras index, then PyPI.
Resolved manifests record each wheel's actual registry origin, not merely the
configured fallback. Indexes must be credential-free HTTPS URLs.

### Published base pins

A per-variant extras index lives next to the base: wheels such as attention
kernels that are compiled against one exact torch, CUDA and Python triple
and are not on PyPI for that triple. A pack that needs a compiled wheel the
extras index does not carry takes the own-environment path described below.

Published variants share one set of base pins: Python 3.14, torch 2.14.1 with
the matching torchvision, numpy 2.5, `opencv-contrib-python-headless` 5.0.
Python 3.14 receives bug fixes until late 2027 and security fixes until
2030; every dependency of the engine and of the popular ComfyUI packs
ships a cp314 or abi3 Windows wheel; `comfy-kitchen` and `triton-windows`
are abi3 against 3.12 and run unchanged. Root pin changes belong to the producer
definition and produce a new base; engine consumers use that base's exact
variant selection, not the generic workspace CUDA closure. The
one exception is `win-nvidia-cu126`: torch 2.14.1 is the last release with
cu126 wheels, so that variant keeps torch 2.14.1 and the matching
torchvision when the others move, and receives only the pins that still
build against it.

Published variants: `win-nvidia` and `linux-nvidia` (cu132),
`win-nvidia-cu126`, `win-cpu`, `linux-cpu` and `mac-arm64` (Apple Silicon MPS).
The Linux NVIDIA base carries the complete CUDA closure, including toolkit,
NVIDIA libraries and triton; these are base-owned, not engine release payloads.
The CPU variants run everything, an order of magnitude slower
than the slowest GPU; they serve users who run the engine locally with
remote workers, and CI and development machines without a GPU. Adding a
variant is a new row, not new machinery: a prospective `win-rocm` uses AMD's
`stable.repo.amd.com/rocm/whl-next/` index with a per-architecture extra,
and a prospective `win-xpu` uses torch from the `xpu` index.

### Choosing the NVIDIA variant

cu132 wheels run on Turing (RTX 20 series, compute capability 7.5) and
newer and require driver 580 or newer on both Windows and Linux, the floor
for any CUDA 13 runtime. cu126 wheels run on Maxwell through Ada and
Hopper (GTX 900 through RTX 40 series) on drivers 525 and newer and do not
support RTX 50 series. torch 2.14.1 is the last release with cu126 wheels,
so `win-nvidia-cu126` stays on it when `win-nvidia` moves on; the R580
driver branch is NVIDIA's last to support GPUs older than Turing and is
supported until mid-2028, so a machine on a current driver can run either
variant.

The environment tools' `catalog --hardware` and the always-on setup planner
share detection and selection. Detection runs
`nvidia-smi --query-gpu=index,name,driver_version,compute_cap,memory.total --format=csv,noheader`
and, on Windows when `nvidia-smi` is absent, reads `Win32_VideoController`
to tell an NVIDIA GPU without a driver from no NVIDIA GPU. Linux also uses
WSL's fixed driver-tool path when it is outside PATH; without a driver tool,
PCI display-card facts distinguish no NVIDIA card from unknown driver facts.
A failed check remains unknown rather than selecting CPU. Selection checks
each card's driver and compute capability against the published manifests,
prefers the newest compatible NVIDIA build and assigns its supported cards.
Explicit catalog `--gpu` selections require every assigned card to support
the selected build. The choice and supported alternatives carry their reasons.
CPU is offered only when no supported NVIDIA card is found; it cannot override
a supported NVIDIA build in the process planner. The command line's explicit
setup variant remains available independently. Each base manifest carries the minimum
driver and the minimum compute capability its torch build supports, so the
rule is data in the base manifest rather than code in the client.

## Updating

```diagram
tag v0.3.1 -> release workflow builds engine wheels -> channels/stable.json
              names engine 0.3.1 + base win-nvidia@<id>

client (dinkster-env or Desktop on behalf of the user):
  fetch channel ............................... 1 KB
  base <id> already in wheels/? yes
  download engine wheels not in wheels/ ....... tens of MB, verified by sha256
  sync builds/N+1 from constraints.txt ... links for everything unchanged
  start supervisor for N+1 on a new port, wait for /api/health
  write current = N+1, stop N's supervisor
  keep N on disk for restore
```

When the channel names a base the wheel store does not have, the client
downloads it first and shows the size before starting. Downloads are ranged
and resumable, hashed while streaming, and retried across the configured
mirror list.

Restore previous is `dinkster-env restore-previous`: rebuild the preceding
successful software snapshot under the restore approval contract, preserving
environment settings and user data. The released `rollback` command remains an
alias, and serialized operation names retain that spelling. The replaced
snapshot stays on disk until garbage collection, which keeps the active and
previous snapshot of each environment, and keeps every wheel and base in the
store that any retained snapshot references.

Snapshot collection uses the last successful activation journal to find the
previous snapshot, not numeric order. A gc journal carries optional
`collectedGenerations`, distinct positive obsolete numbers excluding current;
`previous` and `target` both name current. Trees are durably quarantined under
`.garbage/<journal timestamp>/<number>` before recording complete, then deleted.
Incomplete collection restores quarantined trees before another confirmed
operation; terminal cleanup is retryable. Live or ambiguous obsolete engine
bindings refuse collection. Previously published snapshot numbers are not reused.

`dinkster-env --root /absolute/environment cleanup --plan --json` reports a
read-only snapshot safety preview. `status --json` includes the same
`cleanup` object: `policy`, `current`, `generations` (snapshot number, status and
reasons), `quarantine` (journal, stage and snapshot numbers), and `warnings`.
Rows distinguish retained snapshots, candidates outside current/previous,
and deferred records. A candidate is not authorization for automatic deletion:
durable software-history coverage must also be established before pruning.
The preview never recovers operations, captures history, acquires writer
locks, removes trash, or changes environment settings. Corrupt records report a
reason rather than granting permission to delete. Committed quarantine stays
visible until cleanup succeeds.

`cleanup --automatic off --yes --json` persists the environment's opt-out;
`--automatic on` restores its preference for automatic cleanup. Add `--plan`
instead of `--yes` to inspect without writing. The shared `cleanup.policy`
object reports `automatic` (default true), `previousSuccessfulActivations`
(default 1, allowed 1-100), and `minimumAgeSeconds` (0).
`cleanup --keep-previous N --yes` saves the previous-snapshot count in the
same policy without changing on/off. Both options may be set together.
Retention follows successful activation ancestry rather than numeric folders.
Raising the count never recreates collected trees; lowering applies at the next
eligible collection. These are retention preferences, not proof
of history coverage or deletion eligibility. Changing the preference does not
collect, recover operations, or capture history. The preference lives in
`cleanup.json`, outside activation settings and software history, so restore
does not undo an opt-out. Invalid or linked policy files refuse
policy changes and preview rather than falling back to automatic deletion.
The preference command does not run collection synchronously.

`cleanup --yes --json` retries snapshot-only collection using the same policy,
preview eligibility, environment lock and runtime acquisition lock. It never calls
shared-store GC or stops processes. Busy writers defer; overlapping cleanup
attempts coalesce. `cleanup.lastAttempt` preserves the last attempt's status,
collected snapshot numbers, deferred records and warnings across invocations.
Uncommitted snapshot quarantine is recovered before retry; committed trash
is retried after deletion failures. Shared-store quarantine is left to explicit
cache GC and its recovery.

Successful CLI setup, update, repair, restore previous, restore, start and stop attempt
snapshot-only collection after transaction locks are released. A managed
supervisor also attempts collection after startup and every hour while running,
then after its acknowledged listener/child shutdown receipt. Busy acquisition
locks and overlapping collectors retry after 30 seconds instead of waiting an
hour. Opt-out is checked on each attempt. Cleanup warnings do not change the
successful command result; unreadable maintenance state is also logged. Missing
or invalid legacy history still defers collection. Recorded software identity
covers disposable pack runtime payloads without a per-file inventory; collection
removes links inside those runtimes without deleting their external targets.

Interpreter acquisition and collection share a runtime admission lock in
addition to the existing environment transaction lock. A pending launch protects
its snapshot even if the caller exits before publishing its engine binding.
Collection requires terminal child-cleanup or launch-cancellation receipts for
all recorded launch attempts; a missing receipt retains the tree. A live
supervisor can restart its engine, so its snapshot remains protected even
when its current HTTP engine status is stopped.
Collection defers while activation or move holds the environment transaction lock.
A collection plan made before a later activation must be replanned against
the new current and successful predecessor before any tree is quarantined.
On Linux and Windows, normal managed shutdown and restart also drain owned
worker descendants, including workers blocked before their startup handshake.
Collection does not stop processes. Legacy direct-child-only receipts and
platforms without full descendant-exit proof retain the snapshot.

Shared-store collection preserves the bases, engine caches and hashed wheels of
every extant snapshot in registered environments, except this environment's
approved obsolete trees. Missing environments, unreadable constraints/dependency
locks or linked cache paths refuse deletion. The snapshot-owned provisioner
reports dependency wheel hashes through its read-only `references` operation.
Other-platform hashes are retained too. The extracted uv cache is disposable;
deleting it does not change installed hardlinks or clones. Only recognized
digest-named cache entries are collected; libraries and environment registration
records are never collection targets.
Recorded pack dependency locks are included in the immutable snapshot file
inventory even though pack venv contents remain separately doctor-managed.

A store collection journal additionally carries `collectionStore` (absolute path)
and `collectedStorePaths` (distinct `bases/<sha256>`, `engines/<sha256>`,
`downloads/<sha256>`, `wheels/<sha256>` or `uv-cache` entries). They are parked under
`<store>/.garbage/<journal timestamp>/<relative entry>` in the same transaction.
`<store>/collection` contains the owning journal's absolute path and newline until
recovery or committed cleanup finishes. Any registered environment recovers this
operation under the store and owning environment locks before a confirmed mutation.
Collection acquires registry, store and all registered environment locks and rechecks
the approved deletion set before publishing its journal.

Moving an environment is `dinkster-env move <new-root>`. Within a volume it moves
the root, rewrites the `home` line of every pack venv's `pyvenv.cfg`, and
runs `doctor`. Across volumes it creates a store on the destination volume
if none exists, re-syncs each retained snapshot there from the moved
wheels, and rebuilds the pack venvs, so the link sharing holds on the new
volume. A store that no environment references any more is deleted by garbage
collection.

Move confirmation includes a temporary stop of idle engines. The source stays
authoritative until destination doctor and engine health succeed; the original
named ports and device assignments are restored at the destination, or at the
source after failure. If all bindings are stopped, a temporary engine performs
the destination health check without changing their stopped assignments.
Plans reject absolute or escaping environment symlinks rather than copy broken links.

Move journals optionally carry `relocation`, containing absolute `sourceRoot`,
`targetRoot`, `sourceStore` and `targetStore` paths plus `sourceFiles` (relative
paths mapped to SHA256 identities or `link:` plus the relative link text).
The existing registration snapshot also applies to a move's destination.
An internal probe binding is marked `healthProbe: true` and is removed after
authenticated shutdown. Destination journal publication is staged in the
destination parent's `.dinkster-move-<journal timestamp>` directory before
publishing that directory. The original root retains its diagnostic journals
after commit, and refuses stale engine startup with the destination path.
Cleanup refuses source files that changed after copying. Completed historical
move journals remain diagnostics when neither endpoint is the current root.

An engine swap while a job is running is refused with a message to finish or
cancel the job.

### Journal and failure handling

Confirmed published setup/update acquires and verifies engine/base inputs before
candidate journal publication or environment registration/settings changes. A
dependency incompatibility leaves environment/current/serving-snapshot state and
existing journals unchanged; verified cache population and lock files may remain.
Every admitted update writes `journal/<timestamp>.json` before environment mutation:
the operation, the previous and target snapshot, and the stage reached.
If sync fails, the previous snapshot keeps serving and the target is
deleted. If the target starts but never reports health, the client stops it,
restarts the previous snapshot, and keeps the journal for diagnosis. A
client that finds a journal with an incomplete operation at startup finishes
recovery before doing anything else. The journal is the only record of
update outcomes; Dinkster sends no telemetry, and a user reporting a problem
can export the journal directory.

Journal records use `format: dinkster.journal/1`, `operation` (`setup`,
`update`, `rollback`, `move`, `repair` or `gc`), `previous` (positive integer
or null), `target` (positive integer), and `stage`. Stages are `planned`,
`building`, `starting`, `switching`, `complete` and `rolled-back`. Only
`complete` and `rolled-back` are terminal. A failed operation may also carry
an `error` string, retained after recovery. A malformed record is an error,
not permission to ignore a possibly interrupted operation.

`update --channel <name>` and `update --variant <name>` use the same confirmed
snapshot construction and target-variant workflow replan. Selection updates and
their recovery records carry optional `projectSettings`, with `previous` and `target`
environment.json text strings. Other environment fields, workflow references and additions are
preserved. After health and final revalidation, `switching` writes target settings
before replacing `current`. Interrupted switching restores previous exact text
and the pointer; earlier stages leave settings untouched. Unexpected external
settings refuse recovery, and settings edited after selection refuse restore,
rather than overwrite user edits. Journals without this field keep settings
unchanged. Legacy journal operations named `rollback` reverse the recorded
selection pair without rebuilding; the restore commands rebuild recorded software.

Activation records also retain `bindings`, an array of objects with `name`,
`port`, `gpus` (device-id strings), `running` (boolean) and `targetPort`.
These preserve previous assignments and candidate ports before construction
or startup. Stopped bindings keep `targetPort` equal to `port`; only running
bindings use new candidate ports, excluding the retained stopped assignments.
Private process records live at
`runtime/<snapshot>/<name>.json`; old and new same-name bindings can coexist
without overwriting either process identity. Status follows `current`, but
mutation safety checks inspect all recorded engines. Recovery restores the
previous pointer and running assignments, stops only authenticated candidate
processes and discards newly built failed targets. A retained restore target
is never discarded. Process identity ambiguity leaves the journal incomplete.

Initial setup records `previous: null` and the requested initial binding before
construction. It uses the same health-before-pointer activation path. Recovery
stops the candidate, removes any published target pointer and incomplete target,
and retains a rolled-back journal without selecting a nonexistent predecessor.
CLI setup journals additionally carry `setupRegistration`: absolute `store` and
`registry` paths, prior `project` and `pointer` text (nullable), and boolean
`addedProject`, `addedVolume`, `hadProjects` and `hadRegistry` flags. Recovery
durably restores prior local metadata, removes only the environment reference it
added, and removes a newly added volume mapping only when it still names that
store and no environment references remain. Cached content and persistent lock inodes remain;
a fresh setup may choose another store after recovery. Recovery holds registry,
store and environment locks in the same order as registration, and terminal journal
publication follows durable metadata restoration.
Every managed engine receives its explicit absolute `--generation` path, so
candidate startup and recovery do not follow the current pointer for sources.

Per-instance process receipts are private runtime state under
`runtime/<snapshot>/<name>.process/<sha256 of instance>/state.json`, containing
the instance, lifecycle state and supervisor PID. A launch guard holds the
directory's OS lock through child cleanup. Recovery may cancel a still-pending
launch under that lock; a delayed supervisor then exits without an engine.
Native status, readiness, idle checks and shutdown use instance-bound requests
in this directory. They open no network listener and grant no public HTTP
exception. Only the OS owner with access to this private state can use them.
The supervisor writes a stopped receipt only after cleanup, so interruption
of the updater before its own record write cannot erase shutdown evidence.
A stopped receipt must also carry `descendantsStopped: true` for collection.
The dedicated supervisor owns descendants through Linux child-subreaper or
Windows Job Object membership; a cleanup failure cannot publish that proof.
A dead supervisor without that receipt remains ambiguous. No process receipt
or shutdown credential is added to the exported operation journal.

### Shipping code before it is public

For a release that must exist before an announcement, the engine wheels are
built from the embargoed commit in a private repository, uploaded to the
mirror under their content hashes, and left unreferenced by any channel. At
launch the commits are pushed to the public repository and `stable` is
rewritten to name the already-uploaded artifacts; clients see it within
seconds. The public tag and its GitHub release follow and carry the same
wheels.

## Packs and their dependencies

### Versions and engine compatibility

Official packs have their own versions, independent of engine versions. Each
versioned pack declares both fields in `dinkster-pack.toml`:

```toml
[pack]
name = "my-pack"
version = "1.2.0"
engine = ">=0.0.2.dev0,<0.1"
```

The shared `dinkster-schema` declaration uses public PEP 440 versions and
specifier sets. The range is evaluated against the target engine, including
development versions; a refusal names the pack id, pack version, range and
engine version. A declared range also gates explicit installation and
identical-lock no-ops. Unpublished local sources may omit both fields, but
cannot supply just one.

`src/dinkster/default-packs.toml` contains the default official ids and minimum
versions, not exact versions or byte identities. Target-interpreter source
preparation resolves each id to the newest active compatible registry version
at or above its minimum, including eligible prereleases. The resulting source
lock records exact archive digests for verification; this does not pin the
default declaration to those bytes.

`dinkster.manager prepare-registry-sources --allow-missing` prepares the
available defaults and reports unavailable ids with reasons, including an
empty source lock when the registry cannot be reached. A deliberately empty
snapshot starts a healthy zero-node engine without substituting checkout
defaults. This source-preparation command does not build or activate a
snapshot. Without `--allow-missing`, unavailable sources refuse preparation.

Update source preparation uses `--installed-lock` instead of fresh defaults.
It re-resolves only installed official registry packs, keeps their recorded
registry and minimum installed version, and preserves third-party, local and
git selections. It neither adds defaults nor drops or downgrades installed
packs. An unavailable compatible release refuses the candidate source lock;
`--allow-missing` is not permitted for updates. See the
[registry operating notes](registry-operations.md) for commands.

### Published dependency locks

Externally supplied packs run isolated by default ([pack-authoring.md](pack-authoring.md)). A pack
declares its dependencies in its pack manifest and ships no wheels. At
publish time the publisher, or the registry on the publisher's behalf,
resolves those dependencies against each supported variant's base and
records a pack lock per variant with wheel hashes, so an install on a user's
machine fetches exactly those wheels from their indexes by hash and never
resolves. The no-resolution rule for engine installs applies here too: a
pack install fetches only hashed wheels named by a pack lock. A registry
may mirror those wheels so an install depends on no third-party index.

Some distributions install the same module under different names, and
installing two of them corrupts the module. The pack lock step maps those
names onto the one the base carries and applies the pack's version
constraint to it. The base carries `opencv-contrib-python-headless`, a
strict superset of `opencv-python`, `opencv-python-headless` and
`opencv-contrib-python` for a server process (the GUI functions it drops
cannot run without a display), so a pack naming any of the four, with or
without the `[ffmpeg]` extra, is satisfied by it. The alias table is data in
the engine.

A pack that declares dependencies gets a venv created with `uv venv --python
<snapshot interpreter> --system-site-packages`, so everything in the
snapshot is importable and nothing in it is copied.

uv does not consult the parent interpreter's site-packages when installing,
so a naive install into that venv would download a second torch. Provisioning
therefore runs in two steps:

1. Take the published pack lock for the snapshot's variant, or resolve
   the pack's requirements with the snapshot's `constraints.txt` as
   `--constraints` when there is none (a local directory or git install). A
   pack lock that disagrees with the snapshot on a shared package, or a
   pack that needs a version the snapshot cannot satisfy (torch 2.15
   against a 2.14.1 base, a different Python), fails here with the conflict
   named, and the plan offers the own-environment path instead.
2. Install the locked set minus every package the snapshot already
   provides, from the wheel store first and the pack's declared indexes
   second, each wheel verified against its hash. Wheels shared between pack
   venvs are linked from the uv cache. The pack lock used is recorded with
   the install.

A pack that cannot layer takes its own environment. That is the case when
its pack lock conflicts with the snapshot on a shared package, when it
needs a compiled wheel that neither PyPI nor the extras index carries for
the snapshot's triple. An own environment is a full base bundle of the
variant it needs, shown with its size at plan time, and its own
`dinkster-workers` copy, which then negotiates `workerProtocol` in the hello
exchange like a remote worker instead of assuming it shipped with the
engine.

In-process packs ([in-process-hosting-design.md](in-process-hosting-design.md)) have no venv; their dependencies
must layer cleanly into the snapshot and installing one produces a new
snapshot.

Pack venvs belong to the snapshot they were created over. A new snapshot
rebuilds them from their locks; a pack whose compiled wheels do not exist for
the new base reports that in the plan before the swap.

"Open a terminal" opens into a pack venv or a scratch venv created over the
snapshot, never into the snapshot itself. Drift inside a venv is reported
by `doctor` with a rebuild-from-lock offer. Hand edits to the snapshot are
detected the same way and repaired from the wheel store.

## What a workflow needs

A workflow document already names everything it depends on: every node type
carries the pack id the host attributed to it at schema collection, and
every model reference is a `blake3:` digest with optional resolver leads.
A workflow's requirements are therefore derived from the document, never
hand-written into it. Opening a workflow computes the set of packs (with
the version the workflow was last saved against, recorded by the frontend
on save) and the set of asset digests, and the missing ones become one
plan: install these packs, materialize these assets, from the registries
and resolvers the project trusts. The plan is printed first and runs only on
confirmation, like every other mutating command.

Requirements are hardware-agnostic because packs are. A pack is one id and
one version on every variant; the per-variant pack lock decides which
wheels that means, so the same workflow resolves on `win-nvidia`,
`linux-cpu` or a remote engine without the document saying anything about
hardware. The only hardware a workflow can require is what a pack declares
in its pack manifest's node or provider `devices` list: a node that exists
only for CUDA fails the plan on a CPU variant with that reason, and
a pack with a compiled wheel for one torch triple and not another fails
the same way. `[pack.sandbox] gpu` requests GPU access, not a hard GPU
requirement, and does not exclude CPU execution. Nothing else in the workflow
is variant-specific. A sharing
export can include the derived requirement list next to the document for
tools that cannot compose, but the document stays the source of truth.

A project's needs are the union of what its workflows use plus its extra packs.
Packs are installed in its environment and enabled per project; sharing an
environment does not make every installed pack part of every project's node list.
Selecting another environment variant requires replanning against that variant's
base; the project's workflow documents do not change.

## Frontend

Dinkster selects a versioned `dinkster-frontend` wheel in `scripts/release_sources.json` by its permanent PyPI URL, version, byte size and SHA-256. Dinkster-Frontend publishes the same wheel to PyPI and a GitHub release. Engine builds verify its complete bytes before embedding the application as data in the `dinkster` wheel; rebuilding does not depend on a retained CI artifact or a Node toolchain. The engine release manifest records this frontend selection and its `schemaApi` version.

Managed environments install that frontend wheel into the snapshot. A channel may carry a `frontend` reference with the same fields to select a newer frontend without rebuilding the engine. `dinkster_supervisor.environment_channels --frontend reference.json` validates the pair when producing a channel. `scripts/publish_environment_channel.py --frontend reference.json` verifies the selected wheel before publishing a frontend-only change to the same engine channel; ordinary engine publications preserve a compatible channel override. Discovery refuses a pair outside the frontend's inclusive `engineApi.min` through `engineApi.max` range before acquisition. Snapshot preparation also checks the installed frontend against the actual engine's `SCHEMA_WIRE_VERSION` before activation. The API version is the existing schema wire contract, not an engine package version or worker protocol.

The engine serves an independently installed frontend before its embedded fallback. Each snapshot retains its selected frontend in its hashed requirements and wheel inventory, so repair and restore use the selected bytes. Desktop serves whatever application the active snapshot installed; during development the engine can serve a sibling checkout's build (`discover_frontend_bundle`). Pack frontend extension modules are served from the pack's own files and are unaffected.

## Publishing the engine

### Engine release layout

An engine release is a flat directory of GitHub release assets. The same
directory is the build artifact used by installation checks and publication:

| Asset | Contract |
|---|---|
| `*.whl` | `dinkster` and `dinkster-api` use the engine release version; the independently versioned `dinkster-supervisor` wheel supports the engine CLI's install commands |
| `constraints.txt` | Hashed `uv export --locked --all-packages --no-dev --group engine-base` requirements, excluding editable workspace entries and including exact versions and SHA-256 hashes of the three built workspace wheels |
| `release-manifest.json` | UTF-8 JSON with a trailing LF; `format: dinkster.engine/1`, `repository`, `label`, UTC ISO 8601 `builtAt`, full source `commit`, PEP 440 `version`, integer `workerProtocol`, `workspaceWheels` filenames and `artifacts` rows containing `name`, lowercase hex `sha256` and byte `size`; older manifests carry `tag` instead of label/build date |
| `SHA256SUMS` | One lowercase SHA-256, two spaces, asset basename and LF per line; covers every asset except itself, including the manifest; verifiable with `sha256sum -c SHA256SUMS` |
| `dinkster-source-<version>.zip` | Maintainer source archive; never an installation requirement |

Engine releases contain no first-party pack source archives or bundled schema
catalogs. Their `defaultPacks` metadata names published pack versions from
`src/dinkster/default-packs.toml`. First-party packs are built and published by
`Kosinkadink/dinkster-nodes` against published engine packages. A managed
installation resolves those published defaults against its engine and base,
then records the admitted pack sources in the selected snapshot's lock.

The separate tools workflow uses interpreter definitions pinned from
`Dinkster-Environments`, including its verified SQLite override and functional
probe on Windows. Native ZIPs are published only with the tools manifest, never
with the engine release or on PyPI. Engine finalization rejects native tools
ZIPs. Installation checks, GitHub release upload and PyPI selection consume
the engine-only directory.

The engine release id used by channels is `sha256:` followed by the SHA-256
of the exact `release-manifest.json` bytes. The manifest lists payload assets,
not itself or `SHA256SUMS`, avoiding a circular digest. Artifact names are
basenames relative to the release directory. Clients verify the manifest
against the channel id before trusting its artifact hashes.

R2 engine payloads live at `engine/<label>-<hash8>/`. Each mirror publication
rebuilds `engine/index.json` from the paginated bucket inventory, rather than
appending an entry. Its array lists complete releases newest first, with
`label`, full manifest `sha256` (hex), source `commit`, `version`, `builtAt`,
total byte `size` (including manifest and checksums), and bucket-relative
`path`. Incomplete uploads are omitted until their listed payloads exist
at the recorded sizes; rerunning fills missing objects and rebuilds the index.
Legacy rows retain their original hash-only path and have null label/build
date, sorting after dated releases. Indexes are discovery aids, not identities
or replacements for manifest verification. Local store paths continue to use
full hashes only, never labels.

`dinkster-env status` and `doctor` expose installed labels in their human and
JSON output. The optional `base` descriptor adds a nullable `label`; the
optional `engine` descriptor contains the active snapshot's `release`,
`version` and nullable `label`. These come from identity-matched installed
manifests, not the current channel. Missing legacy manifests omit the
descriptor; an unlabelled legacy or custom manifest yields a null label.
Labels never change the runtime `engines` bindings or local directory names.

The builder uploads no third-party wheels. Repeated `--base-manifest PATH`
inputs select verified `dinkster.base/1` manifests. Their producer-owned
normalized `replaces` names are the sole ownership list, generated in
Dinkster-Environments from variant roots and dependency closure. Ownership is
not inferred from matching bytes across bases. Duplicate variants fail.

The engine manifest's `dependencies` object records one install lock per
variant: its exact `base` id and `wheels` rows containing normalized name,
version, filename, size, SHA256, source index and artifact URL. Base-owned pins
come directly from that variant's base manifest, including backend-local torch
versions and variant-index hashes. Non-base pins come from `uv.lock` and its
hashed export, evaluating target markers and preferring native interpreter
tags over older stable ABI tags. Missing compatible binaries or direct URL
requirements fail assembly; the builder does not fetch wheel payloads.

Confirmed setup/update verifies the selected base against the variant install
lock and fetches missing non-base wheels from their locked PyPI artifact URLs
into `wheels/<sha256>/<filename>`, using exact size/hash checks. It materializes
hashed variant requirements and constructs snapshots offline from the store.
No dependency resolution, source build or alternate-hash fallback occurs.
Before snapshot construction, non-base wheel dependency specifiers must be
satisfied by base-owned versions, including target Python markers and requested
transitive extras. Failure names the requiring distribution and base version.
Older releases without dependency metadata retain their original acquisition
contract. OpenTimelineIO uses `dinkster-opentimelineio==0.19.0`; its import
namespace remains `opentimelineio`.

`--package-index URL` on setup/update selects a simple package mirror instead
of the recorded third-party origins. Only the exact locked filename is admitted;
the lock's size and SHA256 remain authoritative, not index-provided hashes.
The choice is saved in environment `packageIndex` for updates and changes through
the existing activation transaction. It is separate from repeatable `--mirror`,
which selects channel/base/Dinkster artifact hosts. Intact store wheels require
no index access. Repair, restore and move remain offline.

Finalization checks the complete release directory, rejecting third-party
wheel entries and unlisted payloads. `release.yml` enforces 100,000,000 bytes
including manifest/checksums and every engine payload.
An over-budget release fails before upload.

`python -m scripts.acquire_engine_bases --tag base-<variant>-<label>`
accepts repeated exact tags from `Kosinkadink/Dinkster-Environments`, including
legacy `base-<variant>-<id-hex>` selections. A full-id selection first reads the
variant index and prefers its unique labelled publication of that exact id;
an unrelated newer base never changes the pin. Contributor setup uses the same
selection rule. Without a labelled match (or when the index is absent), both
use the hash-only publication. Invalid or ambiguous matching rows, broken
indexes and transport errors refuse rather than silently selecting an alias.
Acquisition validates the label against the canonical manifest's variant and full identity and
writes the original documents to `engine-base-manifests/<variant>/manifest.json`.
The output directory must be new; a failed selection leaves no partial set.
Acquisition requires a published release, complete archive parts with verified
sizes/hashes, canonical manifest identity and compatibility with the engine's
Python, platform, worker protocol and root pins. Only target-applicable non-base
dependency edges constrain base-owned versions to the generic lock, including
optional groups and markers. Interface versions match by public version, and
same-filename interface artifacts retain lock hash checks; base-only closure
versions come from their verified producer index records. `lockedVersion` records
provenance, not an additional requirement. Contributor setup applies the same
interface rule to its generic export. Modern channel construction and client
acquisition instead enforce the exact variant metadata/base id and wheel identities.
GitHub asset digests verify parts when available;
otherwise acquisition streams and hashes the part bytes. The adjacent extras
index must match the selected base and variant; its downloaded size and any
GitHub asset digest are checked, without inventing an extras hash field in the
base manifest. Published tags follow the producer's no-reupload convention;
GitHub's immutable-release setting is not required; channel-aware retention
removes complete old publications under the rule below.
The helper does not
publish, resolve, select latest or turn planning/build-run artifacts into durable
channel locations. The channel writer consumes these qualified documents, not
a second base-id list. A compatible published base set is still required before
channel publication.

The non-default `engine-base` dependency group carries numpy 2.5.1 and
contrib-headless OpenCV 5.0.0.93 in `uv.lock`. The release export explicitly
includes that group and the `dinkster[inference]` extra. The extra holds the
single authored inference version pin; release selections and constraints keep
it in managed snapshots. Source setup exports the same extra. Workspace pack
dependencies also require inference, so `uv sync --all-packages` retains torch
and torchvision. Bare `pip install dinkster` does not install those runtimes;
in-process torch packs require `dinkster[inference]` in the serving interpreter.
These requirements do not embed an index URL. A torch/torchvision bump must have cp314 wheels
for both Windows and Linux on every supported torch index before the lock
moves, not just a PyPI release.

Tag releases use `vX.Y.Z` and require engine workspace source versions to
equal `X.Y.Z`; the supervisor retains its own stable package version. A main
commit uses GitHub release tag `main-<YYYY-MM-DD>-<version>-<hash8>` and public
wheel version `<next patch>.dev<reachable commit count>`. Development builds
publish to PyPI as well as GitHub. The frontend bundle stays embedded even
when its pinned frontend release is unchanged. A temporary source tree gives
the engine and API wheels that version and pins workspace dependencies to
their selected versions without rewriting the checkout or its lock. Supervisor
development wheels use their own next-patch version with the same commit count;
engine and independent tools workflows build identical supervisor wheel bytes.
Supervisor-only source/version changes, including their lock entry, skip engine
build and publication; changes to other lock entries still build an engine.

Pull requests changing release machinery run the build and clean-install
checks without creating a GitHub release or invoking PyPI. Main and stable-tag
publication wait for clean-install checks, then upload `dinkster`, `dinkster-api`,
`dinkster-engine` and `dinkster-supervisor` in independent OIDC trusted publishing
jobs. Each job uploads only its own wheel. Their environments are respectively
`pypi`, `pypi-dinkster-api`, `pypi-dinkster-engine` and `pypi-dinkster-supervisor`.
No PyPI API token is stored. A missing or mismatched PyPI trusted publisher for
`Kosinkadink/Dinkster`, workflow `release.yml` and that environment fails the
upload rather than silently skipping it. Existing versions are not overwritten;
the exact published filename, size and SHA-256 must match the built wheel before
the finalized release manifest binds its PyPI URL and reaches GitHub or a channel.

`pip install dinkster` and the managed channels use the same wheel artifacts.
Channels acquire the exact PyPI files by size/hash with verified release-mirror
fallback; pip resolves those versions from the index. Every
dependency that comes from another Dinkster repository (`dinkster-inference`
for `dinkster-native`, `dinkster-token-verifier` for `dinkster-server`) is a
versioned PyPI release declared like any other dependency, never an archive
or release URL, because PyPI rejects URL dependencies and the setup scripts
must not be the only way to obtain one. torch is declared without an index:
a pip user chooses the index for their hardware the way ComfyUI users do, or
runs `dinkster-env setup`, which applies the variant rule above and installs
the base for the machine.

`dinkster-api` contains the torch-free pack-author and worker-host modules,
including the registry client and `dinkster-doctor`. The engine wheel contains
the scheduler, graph, server and native runtime; inference brings torch into
the engine, not into the API kit. `dinkster-supervisor` stays independently
installable. Development workspace members retain their module-layering
boundaries but are not separate PyPI publications.

## What Desktop adds

- The NSIS installer and Windows code signing; an unsigned Apple Silicon
  macOS app ZIP. The hosted macOS build requires neither an Apple signing
  identity nor notarization. Apple signing remains separate from the native
  tools and engine. Windows signing uses its existing signing environment.
- The Electron shell updater: checks on startup only, installs on the next
  startup rather than at quit, records each attempt in a sidecar marker and
  stops retrying the same version after three failures, and keeps the previous
  installer in the feed so a shell downgrade is possible.
- Environment management: local install roots with their channels and remote
  engine connections. Switching an environment's engine release or variant is
  a selection, not a reinstall: the wheel store is shared, so the new snapshot
  syncs from wheels already on the volume and only missing wheels are downloaded.
  These install records are separate from the projects that use an environment.
- Windows and the tray, including the single top bar: `titleBarStyle:
  'hidden'` with the window-controls overlay on Windows and Linux and inset
  traffic lights on macOS, while the frontend reserves the overlay area and
  marks its bar as the drag region.
- Hardware checks before a download, applying the variant rule above to the
  GPUs the user assigned to the engine, with the choice and the reason shown
  and an override; when no NVIDIA variant fits, the dialog names what would
  be needed and offers CPU as a choice rather than falling back to it.

Everything else Desktop does for environments is a call into `dinkster-env`
or the supervisor station, and the same commands work without Desktop.

## Hosting

GitHub releases host Dinkster artifacts first. R2 under `releases.dinkster.org`
mirrors them with no egress cost, and clients try artifact mirrors in a configured
order. Third-party engine wheels come from their locked package origins or an
explicit package mirror, not the Dinkster artifact mirror. Retention keeps
every stable engine release, every channel target and the newest ten distinct
main releases. Older engines carrying third-party wheels are not kept by the
newest-ten rule, but channel targets remain protected. Per base variant, it
keeps every channel target, its predecessor by publication order and every
newer base pending adoption. Labelled aliases share the full content identity;
hash-only copies remain until channels use verified labelled copies and fresh
channel installs succeed. Unknown directories and unmatched tags stay.

The engine workflow runs one retention step after verified channel publication;
the base workflow does the same after all publishers succeed. Both use the
shared module and tracked retention.json policy from a landed
Dinkster-Environments pin. Publication/channel writes and retention share a
conditional bucket lock across repositories. The release-retention workflow
artifact lists every candidate directory, its bytes and the complete keep set.
Deletion requires recorded approval and the real dry-run listing posted before
application. Until then the workflow only reports. Application removes matching
GitHub releases/tags by exact manifest commit or label, logs already-absent
releases, updates bucket indexes and reports remaining bytes. There is no
separate GitHub-only prerelease pruner. Local installed content is not refetched
or renamed. A region-specific mirror is one more
entry in the client's mirror list and, when Dinkster does not operate it,
serves only signed documents.

## Decisions

Settled:

- Base pins: Python 3.14, torch 2.14.1, numpy 2.5,
  `opencv-contrib-python-headless` 5.0; `win-nvidia` on cu132;
  `win-nvidia-cu126` keeps torch 2.14.1 when the other variants move.
- Default engine installs fetch artifacts named by hash on either channel.
  Rebuilding from a saved base manifest verifies the original pins without resolving.
  Explicit `setup --from-scratch` instead resolves the checkout's `uv.lock`
  locally using the selected producer variant's torch index. `--source` selects
  the checkout, `--variants` selects producer definitions, and `--python` explicitly
  selects a host interpreter when no producer interpreter row fits. The pinned
  interpreter is verified from the producer definition and cached separately;
  denying interpreter release access requires that verified cache or an override.
  Local base
  manifests and snapshots carry `source: local`. Doctor checks their recorded
  inventory; channel updates refuse them and offer a fresh published install.
  Desktop and automatic updates never select this development/fallback mode.
  Packs over a local base resolve against that snapshot's constraints rather
  than selecting a published variant pack lock.
- Separate `Dinkster-Environments` repository; variants `win-nvidia`,
  `win-nvidia-cu126`, `win-cpu`, `linux-nvidia`, `linux-cpu` and `mac-arm64`;
  a per-variant extras index for wheels compiled against one torch triple.
- NVIDIA variant chosen by driver, then by the lowest compute capability
  among the engine's assigned GPUs, detected with `nvidia-smi` and a WMI
  fallback, with an override; CPU is offered explicitly when no NVIDIA
  variant fits, never chosen silently.
- Packs declare dependencies and ship no wheels; a pack lock per variant is
  recorded at publish time; wheels are fetched by hash at install.
- The base carries `opencv-contrib-python-headless` and the pack lock step
  maps every opencv distribution name onto it.
- One wheel store and uv cache per volume, shared by every environment on it;
  switching an environment's engine release or variant is a selection.
- Snapshots are linked from the shared store, hold their own interpreter
  tree, and are immutable; restore rebuilds recorded software; the previous
  snapshot is retained; an interrupted update found in the journal at
  startup is rolled back before anything else.
- `dinkster-env move` relocates an environment within or across volumes and
  keeps the link sharing.
- Pack venvs layered with `--system-site-packages` and two-step constrained
  provisioning; rebuilt from their pack locks for each new snapshot; own
  environment when a pack conflicts with the base or needs a compiled wheel
  no index carries; installing an in-process pack makes a new snapshot.
- A terminal opens into a pack or scratch venv, never into a snapshot;
  `doctor` reports drift and repairs from the store.
- Frontend pinned by commit in Dinkster and packaged into the engine release
  from the per-commit bundle `Dinkster-Frontend` publishes.
- Channels `stable` and `nightly`, both prebuilt by the same workflow;
  `minimumDesktopVersion` in the channel file.
- Engine wheels published to PyPI by main and stable-tag workflows;
  cross-repository dependencies are versioned PyPI releases.
- Signing workflows run on tag push behind an owner-approved environment;
  a hand-dispatched run needs the same approval.
- Electron shell updater checks on startup only, installs on the next
  startup, stops retrying a version after three failures, keeps the previous
  installer in the feed.
- Environment operations live in Dinkster; Desktop is a client.
- Engine swap refused while a job runs.
- No telemetry; local journal only.
- Embargoed releases: artifacts uploaded unreferenced, made live by one
  channel write.
- Hosting: GitHub releases first, R2 mirror; channel-aware retention keeps
  stable engines, newest main engines, base predecessors and pending bases.
- Manifest signing is a reserved field, required for any mirror Dinkster
  does not operate.
- A registry is the trusted source for pack browsing, resolution and
  download; a registry may also mirror pack wheels.
- Workflow and project requirements are derived from the document (pack
  attribution and asset digests), never declared by hand, and are
  hardware-agnostic except where a pack manifest says otherwise.
