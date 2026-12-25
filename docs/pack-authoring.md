# Writing a Dinkster pack

A pack is a directory with a `dinkster-pack.toml` manifest and the Python
module(s) it names. Externally supplied packs load in an isolated worker by
default (own process, optionally own venv); the authoring contract is the
same for in-process packs. Everything you need comes through one import:

```python
from dinkster_api.v1 import ...
```

That door only ever grows within v1 - nothing behind it is renamed or
changed incompatibly (breaking changes would mean a `v2` module, not edits).
Internal `dinkster_*` modules stay physically importable because this is
Python, but they carry no promise and `dinkster doctor` flags them.

Placement and sandbox grants remain host policy. A pack declares the OS
resources it needs, but that declaration grants nothing by itself. Dinkster-owned
packs may run in-process in the same environment, where sandbox declarations
do not apply and updating one may require restarting the inference process.

## Making only needed outputs

Inside `execute()`, `needed_outputs()` from `dinkster_api.v1` returns a
frozen set of the elaborated output ids needed by the invocation. `None`
means all outputs are needed, including ordinary calls outside an engine.
In dynamic graphs, non-idempotent and run-controlling nodes are asked for all
outputs so that a later consumer cannot repeat a side effect.
Existing nodes can ignore the query and keep returning every output.

```python
needed = needed_outputs()
outputs = {"fps": read_fps(video)}
if needed is None or "images" in needed:
    outputs["images"] = decode_frames(video)
return cls.outputs(**outputs)
```

Omit an unneeded output from the returned mapping. Do not return `None` or
`ABSENT` to mean unmade: those retain their value and deliberate-absence
semantics. Omitting a needed output or returning an undeclared output is an
error. Dotted ids identify nested outputs and dynamic members; return their
normal nested mappings, with only unneeded leaves omitted.

Demand is invocation-local and crosses isolated and remote worker boundaries.
It includes participating consumers and preview-marked outputs; a direct node
target requests all its outputs unless `Engine.run()` or `run_compiled()`
receives `requested_outputs={"node_id": ["output_id"]}`. Selection keys must
be target node ids; each selection contains unique declared output ids.
Region output bindings request only their corresponding body outputs, with
state and loop conditions retained for iteration. A cached result is reusable only when it
contains every output the new invocation needs. Otherwise the node executes
again with the union of the old and new demand, retaining the fuller result.
The value of an output that is made must not depend on which other
outputs were requested, so complete cached results can serve smaller requests.

Start from [dinkster-pack-template](https://github.com/Kosinkadink/dinkster-pack-template).
Click **Use this template**, clone your new repository, and follow its README.
It includes a node, tests, a wheel build and guarded registry publication,
checked against published Dinkster packages without an engine checkout.

For a complete build, test, submission and withdrawal example, follow
[Submit a node pack](registry-submission.md).

## Building a registry wheel

The distribution name equals `[pack].name`. Each pack, first-party or
third-party, ships exactly one top-level import package: the pack name with
`-` and `.` replaced by `_`. For example, `my-pack` is distribution `my-pack`
and package `my_pack`. A types-only pack follows the same rule with zero nodes.

Build a deterministic pure-Python wheel from the manifest and package sources:

```console
dinkster pack archive ./my-pack --output ./dist
```

`[pack] version` and `engine` are required for publication. The command writes
`my_pack-<version>-py3-none-any.whl` and prints its whole-file `sha256:<hex>`.
An explicit output filename must be the canonical wheel filename. METADATA
Name, Version and Requires-Dist derive from the manifest, not a separate
release identity in `pyproject.toml`. The wheel contains
`my_pack/dinkster-pack.toml` and its relative resources inside `my_pack`,
plus standard METADATA, WHEEL and SHA-256 RECORD files. Installed discovery
reads distribution metadata without importing node code.

Wheels are the only publishable format: no source distributions or Dinkster
ZIP archives. A release contains one `py3-none-any` wheel; admission refuses
Python ABI and platform tags with `wheel.platform-tag`. Admission refuses `.pth` files,
entry points (including console scripts), and import names already owned by
another admitted pack or library. Doctor reports `wheel.distribution-name`
and `wheel.import-name` for identity violations.

Registry archive size, file count, path, and expanded size limits are checked
before output is written. Symlinks are rejected;
version-control, environment, cache, dependency, and build directories are
omitted at every depth.

The registry alone writes `/static/<variant>/simple/<normalized-name>/`.
Its PEP 503 links identify wheel filenames and whole-file `#sha256=` hashes.
Pack metadata, schemas, locales, replacements and install locks share the
`/static/` prefix. The host installs the registry's exact pins with uv and
hash verification; it does not freely resolve dependencies against the index.
Per-pack virtual environments remain isolated.
Engine-provided packages must satisfy the pack's declared requirements and its
private dependency wheels' requirements, not the versions recorded at publication.
Private dependencies remain exactly locked; the install lock's base identity records
publication provenance, so an otherwise compatible engine base or engine-provided
dependency update does not require a new pack release.
The schema 2 `/static/packs/index.json` catalog lists one entry per pack:
`name`, `publisher`, `latestVersion`, `library` and a static-relative `url`
such as `packs/my-pack/index.json`. That per-pack file has `schemaVersion: 2`,
`name` and `items` listing only that pack's active public releases.
Each release contains engine requirements, install lock pointers and a `wheels` array with
`filename`, `sha256`, `url`, `size`, `digest` and `tags` on its single wheel.
The host selects compatible tags and verifies the selected wheel's hashes.
Only schema 2 is supported; schema 1 all-releases indexes refuse.
Each operation caches its catalog and reads only selected per-pack
files; no dynamic API is needed, including on a static file-copy mirror.
Managed preparation shares the snapshot between source selection and dependency
lock acquisition in disposable scratch storage, removed when preparation ends.

Shared implementation belongs in a library wheel without a pack manifest or
node/type claims, such as `my-core`, listed in the pack's `requires`.
`requires` must never name a published pack (`wheel.requires-pack`).
`[pack.dependencies]` expresses pack composition requirements and permits
imports of that pack's public helpers. Private modules and names remain
forbidden. No first-party library is required to publish a pack.

Store pack resources in a form the admission scanner can read; compressed
resource files (gzip, ZIP, zstd, xz, tar) are held for review.

## The manifest: dinkster-pack.toml

```toml
[pack]
name = "my-pack"                 # the pack id; also the attribution key
publisher = "my-publisher"       # checkout publisher identity
# namespaces = ["my-pack"]       # node-type claims; default: the pack name
# type-namespaces = ["my-pack"]  # type id or namespace claims; default: the pack name
# uses-types = ["seg-pack.SEGS"] # other packs' types used without requiring them
requires = ["numpy>=1.26"]       # pip requirements; PIN them (doctor warns)

[pack.sandbox]
gpu = false
network = false
network-origins = []             # exact HTTPS origins, e.g. ["https://api.example.org"]
writable-mounts = false

[pack.contracts]
host = "dinkster-pack-host/1"        # composition/hosting contract
api = "dinkster-api/v1"             # author API imported by the pack

[pack.dependencies]
# model-provider = ">=2,<3"       # composition order and release compatibility

[pack.requirements.capabilities]
# "model-provider.video-generation" = ">=2,<3"

[pack.capabilities]
# "my-pack.image-operations" = "1.0.0" # exact provider release version

[pack.entry]
nodes = "my_pack:NODES"    # module:attr -> sequence of Node classes
types = "my_pack:register_types"   # optional: fn(TypeRegistry) -> None
# reservations = "my_pack:PLANNER" # optional: memory policy (advanced)
# consumers = "my_pack:CONSUMERS"  # optional: governed memory (advanced)

[pack.presentation]              # all optional; badge data, never identity
display_name = "My Pack"
abbr = "MP"                      # <= 8 printable ASCII; search palette chip
mark = "M"                       # one compact glyph (emoji ok); header chip
color = "#4a7d5e"                # chip fill, #rrggbb
icon = "icon.png"                # raster badge, see below

[pack.frontend]                  # optional static files for pack UI
assets = "frontend"

[pack.settings]                  # optional settings shown by the frontend
schema = "settings.schema.json"

[[pack.blueprints]]              # optional starter workflows, see below
id = "upscale"                   # unique within the pack; closed name grammar
name = "Upscale"
description = "Content-level upscale: image in, image out"
tags = ["image", "upscale"]
boundary_inputs = ["core.image"]   # optional: declared boundary type ids
boundary_outputs = ["core.image"]  # (search hints, passed through verbatim)
file = "blueprints/upscale.json" # a workflow document inside the pack dir
```

Entries are `module:attr` strings resolved inside the worker process, with
the pack directory on `sys.path`. Loading the manifest itself never imports
pack code.

Packs whose nodes come from a remote gateway catalog declare
`node-source = "remote-gateway-catalog"` in `[pack]`. This is the only supported
node-source value; omit it for static entry schemas. A declared catalog-driven
pack may expose zero static nodes while offline. Doctor reports the declaration
as `nodeSource` in JSON and does not warn about that empty static node list;
entry imports and all other checks still run and must succeed. The declaration
does not grant network access or bypass registry integrity or ownership checks.

## Static frontend assets and settings

`[pack.frontend] assets` names a directory relative to `dinkster-pack.toml`.
The host recursively loads its regular files when the pack loads and serves
each file at:

```text
/packs/{packId}/static/{path-relative-to-assets}
```

For example, `frontend/styles/panel.css` in `my-pack` is available at
`/packs/my-pack/static/styles/panel.css`. The response contains the exact file
bytes and a MIME type inferred from the filename; an unknown extension uses
`application/octet-stream`. Reads require an authenticated principal. There is
no directory listing, and a missing pack, missing file, directory path, or
traversal attempt returns 404.

The assets path must be non-empty, relative to the pack, resolve inside the
pack directory, name a directory, and contain no symlink at the root or below
it. A tree may contain at most 256 files, each at most 4 MiB, with at most
16 MiB total. These bounds keep pack discovery predictable. Bytes are captured
at load time, so changing a file on disk does not change what a running server
returns; reload the pack to publish changed bytes.

`[pack.settings] schema` names a UTF-8 JSON Schema file relative to the
manifest. This example defines every field shape the Settings page supports:

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "additionalProperties": false,
  "properties": {
    "enabled": {
      "type": "boolean",
      "title": "Enable enhancement",
      "description": "Apply the pack enhancement to new runs.",
      "default": true
    },
    "quality": {
      "type": "integer",
      "title": "Quality level",
      "default": 2,
      "minimum": 1,
      "maximum": 5,
      "multipleOf": 1
    },
    "strength": {
      "type": "number",
      "title": "Strength",
      "default": 0.5,
      "minimum": 0,
      "maximum": 1,
      "multipleOf": 0.05
    },
    "mode": {
      "type": "string",
      "title": "Processing mode",
      "default": "balanced",
      "enum": ["fast", "balanced", "quality"]
    },
    "prefix": {
      "type": "string",
      "title": "Output prefix",
      "description": "Prepended to generated filenames.",
      "default": "enhanced"
    }
  },
  "required": ["enabled", "quality", "strength", "mode", "prefix"]
}
```

This is a deliberately closed JSON Schema subset, not arbitrary JSON Schema:

- The root must be a non-empty object schema with `type: "object"`,
  `additionalProperties: false`, `properties`, and `required`. `$schema` is
  optional. No other root keywords are accepted.
- Every property is required, and `required` lists every property once in the
  same order as `properties`. Setting names start with an ASCII letter and then
  use only ASCII letters, digits, `_`, `.`, or `-`.
- A field has `type`, non-empty `title`, and `default`. Optional `description`
  supplies help text. No other field keywords are accepted.
- Supported types are `boolean`, `integer`, `number`, and `string`. The
  Settings page renders them as a checkbox, integer/number input, and text
  input respectively. A string `enum` renders as a select control.
- `minimum`, `maximum`, and positive `multipleOf` apply only to numbers and
  integers. Numbers must be finite. Integers and integer constraints must be
  within JavaScript's safe integer range. `minimum` cannot exceed `maximum`.
- A string `enum` contains unique strings. Every default must satisfy its type,
  enum, and numeric constraints.

The schema file is limited to 64 KiB. Duplicate JSON object keys, invalid
UTF-8 or JSON, non-finite numbers, unsupported keywords, and inconsistent
defaults or constraints are rejected rather than ignored.

The frontend discovers configured packs through `settings: true` in the
`/api/nodes` packs table, then uses these authenticated endpoints:

```http
GET /api/packs/my-pack/settings
```

```json
{
  "packId": "my-pack",
  "displayName": "My Pack",
  "schema": {
    "type": "object",
    "additionalProperties": false,
    "properties": {
      "enabled": {
        "type": "boolean",
        "title": "Enable enhancement",
        "default": true
      }
    },
    "required": ["enabled"]
  },
  "values": {"enabled": true}
}
```

The first GET returns schema defaults. Updates send the complete values object,
not a patch:

```http
PUT /api/packs/my-pack/settings
Content-Type: application/json

{"enabled": false}
```

A successful PUT returns the same response shape as GET with the accepted
values. Omitted, additional, incorrectly typed, out-of-range, non-finite, or
oversized values return 400 and leave the previous object unchanged. The
complete values object is limited to 64 KiB. An unknown pack or a pack without
declared settings returns 404. Unauthenticated requests return 401; PUT also
requires `settings:write` and returns 403 without it. Unreadable stored data or
a persistence failure returns 500.

With `python -m dinkster.serve --library-root <root>`, the host stores accepted
values in the library through its helper, one record per pack. Packs do not read
or write these records themselves. Without a library root, values live in memory
and reset when the server restarts. A pack schema change does not silently
coerce stored values: incompatible stored data causes GET to fail until a valid
complete object is PUT.

`dinkster doctor` treats invalid asset or settings declarations as
`manifest.invalid` publish blockers. It rejects missing, absolute, escaping,
symlinked, incorrectly typed, unreadable, or over-budget paths and files. It
also rejects malformed or unsupported settings schemas. These failures stop
the whole declaration instead of advertising assets or controls that the host
cannot serve safely and consistently.

`[pack.sandbox]` is explicit even when all needs are false; `dinkster doctor`
warns when the table is absent. `gpu` requires a matching per-pack host grant.
`writable-mounts` allows writes only to mounts the operator
configured as `readwrite`; every other configured mount remains read-only.
`network-origins` lists the exact HTTPS origins an allowed pack needs; sandboxed
workers receive those origins automatically. A nonempty list implies `network = true`.
Origins cannot contain credentials, paths, queries or fragments; invalid entries
refuse manifest loading and name the offending value. Equivalent origins are
normalized and deduplicated. Each execution part declares its own list.
Legacy `network = true` without a list still requires host-supplied origins.
The host routes exact HTTPS grants through a
per-worker Unix-socket proxy while direct networking, including loopback,
stays blocked. `DINKSTER_EGRESS_PROXY` names that socket; clients send standard HTTP
CONNECT requests over it and perform TLS through the resulting tunnel. The
table never grants raw network access or expands filesystem or device authority. A
sandboxed server cannot change the grants of running workers. With
`--allow-mount-changes`, edits are saved for the next controlled server restart;
running workers retain their original grants.

When the server has a library root, every isolated worker receives dedicated
persistent storage in `DINKSTER_PACK_SCRATCH`. Use it for disposable pack caches
or generated state that should survive worker restarts; the operator owns
retention and cleanup. In an OS sandbox, sibling scratch directories are not
visible, and `HOME` and `TMPDIR` resolve to a private temporary directory. Packs
hosted in one worker group share one group scratch directory, so group members
must not treat scratch contents as confidential from each other. Moving a pack
into or out of a group changes its scratch path. In-process packs do not
receive per-pack scratch because they share the serving process.

A provider may implement a schema owned by another pack without taking over
its identity or attribution:

```toml
[pack]
name = "my-provider"
executes = ["schema-owner.generate"]

[pack.arms]
native = ["schema-owner.generate"]

[pack.entry]
nodes = "my_provider:NODES"
arm_nodes = "my_provider:ARM_NODES"
```

`NODES` must expose the exact owner schema for every `executes` claim.
`ARM_NODES` maps each declared arm name to alternate implementations with
that same schema. The default provider body and its alternate bodies share
one worker session, while the schema remains published and attributed by the
owner pack. The default body owns lazy demand decisions; alternate bodies
receive the resolved inputs selected by that hook. The owner hook must account
for any provider selector that changes which lazy inputs execution needs.

Model-backed vision packs additionally declare how they implement stable
provider-selecting schemas:

```toml
[pack]
name = "depth-provider"
namespaces = []
executes = ["dinkster.preprocess.depth"]

[[pack.vision-providers]]
choice = "dinkster.vision.depth"
node = "dinkster.preprocess.depth"
model = "depth-family-v2"
devices = ["cpu", "cuda"]
dtypes = ["float16", "float32"]
batching = "batch"
artifacts = ["depth-model"]

[[pack.assets]]
id = "depth-model"
name = "Depth model"
digest = "blake3:<64 hex characters>"
file = "models/depth.safetensors"

[pack.entry]
nodes = "depth_provider:NODES"
```

The pack name is the compatibility provider id. Owner schemas declare this as
an optional hidden input, so old workflows can retain an exact implementation
pin while new workflows describe only user intent. `choice` must be the remote
combo route used by the schema's `provider` input, `node` must appear in
`executes`, and each artifact must be a digest-pinned `[[pack.assets]]` entry.
When the owner exposes a semantic `model` combo, every provider declares the
matching non-automatic option value. An omitted provider resolves
deterministically from that model and the compatible live arms before graph
compilation and asset preflight. A literal legacy provider remains pinned.
Provider artifact references are conditional: a resolved or literal provider
selection preflights only that provider's models, while a linked model or
provider selection preflights every installed provider for the node. Declared
assets require explicit digest consent before acquisition and are never
downloaded during node execution. Current remote workers advertise equivalent
provider declarations and artifact associations. An explicit empty declaration
is authoritative evidence that a worker cannot provide the capability. Absence
from an older peer is uncertainty, not proof of incompatibility: composition
may use that worker only when its exact compatible pack execution surface
serves the node, and diagnostics and receipts report the actual remote pack.
`devices` accepts
`cpu`, `cuda`, `mps`, `rocm`, and `xpu`; `dtypes` accepts `float16`,
`bfloat16`, and `float32`;
`batching` is `batch` or `per-image`. Composition dispatches each invocation
to the resolved pack without changing the stored workflow.

External text-generation providers use the same pack id selection without
vision artifact or batching metadata:

```toml
[pack]
name = "generation-provider"
namespaces = []
executes = ["schema-owner.generate"]

[[pack.generation-providers]]
choice = "schema-owner.generation.providers"
node = "schema-owner.generate"
label = "Hosted text service"

[pack.entry]
nodes = "generation_provider:NODES"
```

The owner schema declares an optional advanced `provider` combo whose remote
route is `/api/choices/<choice>` and owns that choice as an empty static list.
Composition presents each configured provider by its human-facing `label`.
Omitting the input uses the normal composed execution provider; selecting a
service stores its compatibility pack id and routes execution to that pack.
Each declared `node` must appear in `executes`. One pack may declare multiple
generation nodes against the same choice id. Provider-marked arms are ordered
after normal execution providers and cannot become the default while a normal
provider is live.

A schema-owner pack that intentionally supplies no executable body declares
that boundary explicitly:

```toml
[pack]
name = "schema-owner"
schema-only = ["schema-owner.generate"]
```

The named node must still be present in `NODES` so composition can validate its
schema. The live serving surface withholds it until another pack claims the
exact node id through `executes` with a matching signature; direct internal
planning before then fails plainly, and the placeholder class is never run.
Schema-only nodes cannot declare same-pack body arms or lazy inputs because
there is no owner execution body for those contracts. A
development composer may stage the owner before its provider. Atomic startup
and production activation refuse an incomplete generation; progressive
non-strict startup retracts an incomplete owner and packs that depend on it,
leaving an explicit pack-failure receipt instead of an unroutable node.
Remote sessions do not have a live removal seam: if a remote provides only
part of one schema-only owner's nodes, that incomplete startup is fatal. A
configured remote must provide every otherwise-unimplemented node of an owner
or none of them.

Contracts and requirements are checked before execution. A host/API contract
mismatch, missing or incompatible capability, duplicate capability provider,
or dependency cycle refuses the candidate composition.
Pack dependencies determine provider ordering and permit imports of public
helpers. Capability requirements do not grant Python imports between pack
implementations.

Every resolved composition has one canonical digest over its mode, pack
versions, artifact digests, and requirement-to-provider mapping. Production
composition requires artifact-pinned packs. Raw local packs compose in
development mode, and that mode remains part of the provenance record. Pack

Names live in one closed grammar: lowercase ASCII letters/digits in
segments joined by single `-`, `_`, or `.`, starting with a letter, at
most 64 characters. The three separators are ONE identity - `foo-bar`,
`foo_bar`, and `foo.bar` are the same name everywhere (this killed a whole
class of ComfyUI "one pack looks like two" drift). `namespaces` declares
the node-type prefixes your pack claims (default: your pack name); every
node type you announce must sit under a claim at a `.` boundary
(`my-pack` covers `my-pack.shout`, never `my-pack-extra.shout`). Claims
are just that - claims: the local host refuses overlapping claims between
installed packs, and the public registry (not your manifest) is the
authority for who owns a namespace. `std`, `comfy`, `core`, `dev`, and
`dinkster` are reserved roots; only publisher `dinkster` may claim them or
names nesting under them, including when the pack name uses that root.

`[pack.presentation]` is pixels only: it never joins schema signatures,
cache identity, or documents, and malformed fields warn-and-drop (a bad
emoji never stops your pack from loading). The icon must be exactly 64x64,
a static PNG or WebP (sniffed from the bytes - the extension is ignored),
at most 64 KiB, and inside the pack directory. It is served to frontends
by digest with immutable caching; change the image, ship new bytes.

## Frontend modules

`[[pack.extension.frontend-modules]]` publishes a package-relative JavaScript
module with declared privileges and contribution ids. Contribution kinds use
this closed vocabulary: `widgetKind`, `widgetView`, `previewRenderer`,
`textEditorExtension`, `menu`, `command`, `keybinding`, `setting`,
`canvasLayer`, `nodeDecoration`, `hostUi`, `searchProvider`,
`workflowObserver`, `eventConsumer`, `workflowImporter`, `editor`,
`editorBinding`, `panel`, and `virtualNode`. A `virtualNode` contribution needs
the `graph-editor-canvas` privilege and lets a compatible frontend register a
frontend-owned document node that never enters backend execution requests.
Unknown kinds are rejected when the manifest is loaded.

## Blueprints

`[[pack.blueprints]]` entries ship starter workflows with your pack: plain
JSON workflow documents (authored and saved in the frontend - the same
format both directions) exposing content-level inputs/outputs so a freshly
installed pack is usable without visiting a wiki. Blueprints are DATA,
never code: the backend validates only well-formed JSON with a top-level
object, UTF-8, path containment, and size caps (1 MiB per blueprint,
16 MiB total per pack - blueprints are graphs, not assets; reference
models by digest, don't embed bytes), and captures a sha256 digest.
Document semantics belong to the frontend.

Rules that matter: `id` is unique within your pack (the pack id namespaces
it on the wire) and follows the same closed name grammar as pack names;
`description` and `tags` are optional. `boundary_inputs` and
`boundary_outputs` are optional lists of type-id strings declaring the
blueprint's boundary interface - author-declared search hints passed
through VERBATIM so frontends can port-filter blueprints without fetching
bodies. The backend never derives them from the document or checks them
against it; declaring types your document doesn't have makes your
blueprint show up in the wrong searches, nothing more. A malformed entry
warns and drops ALONE - your pack and its sibling blueprints always load.
Frontends see descriptors
(`{id, name, description?, tags?, boundaryInputs?, boundaryOutputs?, digest}`)
inline in the `/api/nodes` packs table and fetch the document lazily from
`GET /api/packs/{packId}/blueprints/{id}` with immutable digest caching -
change the document, ship new bytes, get a new digest. Blueprints never
join schema signatures or execution identity.

## Templates

`[[pack.templates]]` entries ship complete starter workflows shown in the
new-workflow gallery. They use the same `id`, `name`, optional `description`,
`tags`, and JSON `file` rules as blueprints. `family` groups the template in
the gallery, `models` lists exact required model filenames, and `assets`
lists required pack-local `[[pack.assets]]` ids. An optional `thumbnail`
names a static 64x64 PNG or WebP under the pack directory.

```toml
[[pack.templates]]
id = "starter"
name = "Starter workflow"
description = "A minimal generation workflow."
family = "example.image"
tags = ["starter", "image"]
models = ["example-model.safetensors"]
assets = ["example-model"]
file = "templates/starter.json"
thumbnail = "templates/starter.png"
```

Descriptors are paged by `GET /api/templates`. Workflow and thumbnail bytes
use immutable digest caching at
`/api/packs/{packId}/templates/{id}` and
`/api/packs/{packId}/templates/{id}/thumbnail`.
The workflow file carries its saved `environment` stamp: `nodes` maps every
instantiated nonvirtual type to its explicit `pack` id and genuine schema
`signature`, and `packs` records each required pack's `version`. Capture
these from the producing catalog; never infer ownership from type names.
This lets a fresh project identify needs before enabling those packs.
Attribution does not enable packs or authorize model transfer. Stamps are
part of the immutable file bytes, so changing one changes the template digest.

## Documentation

Declare documentation explicitly and keep it with the nodes it describes:

```toml
[pack.docs]
dir = "docs"
default_locale = "en"
```

Pages are discovered at `docs/nodes/<node_type>/<locale>.md` and
`docs/guides/<slug>/<locale>.md`. Shared media lives beneath
`docs/assets/`. Dinkster accepts `en` and `zh`; every node or guide must ship
the pack's default locale. Core packs use this same layout.

Each page starts with TOML front matter between `+++` lines:

```markdown
+++
title = "Shout"
summary = "Uppercases text and repeats it."
schema_version = 1
+++
```

`title` and `summary` are required. Node pages may include the current
positive integer `schema_version`; doctor warns when it trails the live
node schema. Keep `NodeSchema.description` to one or two sentences for
search results. Doctor warns above 240 characters; longer explanations
belong in the page. Front matter rides the `/api/docs` descriptor, not the
fetched page body; the page digest addresses the exact body-only Markdown
bytes.

The renderer supports headings, paragraphs, emphasis, inline and fenced
code, ordered and unordered lists, links, images, tables, and block quotes.
Raw HTML is stripped. Links allow only `https:`, `mailto:`, and `dinkster:`.
Markdown images must name an exact `assets/...` path. Videos use:

````markdown
```dinkster-media
asset = "assets/demo.mp4"
caption = "What the example produces"
poster = "assets/demo.webp"
```
````

`asset` is required. `caption` and `poster` are optional, and media never
autoplays. Guides can link to a blueprint or template declared by the same
pack. Declare exactly one target:

````markdown
```dinkster-example
template = "map-and-gather"
caption = "Map values and gather the results"
```
````

Use `blueprint` instead of `template` for an insertable blueprint. `caption`
is optional. Reference a node declared by the pack with:

````markdown
```dinkster-node
node = "dinkster.route.gate"
```
````

Unknown fields, targets, and node types are authoring errors. Optional
`guide.toml` fields beside a guide are `order`, `tags`, and
`guide_kind = "tour"`.

Pages are capped at 256 KiB, images at 2 MiB, videos at 16 MiB, and all
documentation at 32 MiB per pack. Allowed assets are PNG, JPEG, WebP, GIF,
SVG, MP4, and WebM. Invalid paths, locales, pages, references, or assets
warn and drop only the affected content; they never stop the pack.

Documented `/api/nodes` entries carry `hasDocs: true`.
Descriptors are paged through
`GET /api/docs?q=&kind=&pack=&id=&limit=&cursor=` and bodies are fetched by
digest from `GET /api/packs/{packId}/docs/pages/{digest}` and
`GET /api/packs/{packId}/docs/assets/{digest}`. A matching `If-None-Match`
returns 304; successful bodies are private, immutable, and cached for one
year. Locale fallback is exact locale, base language, pack default, `en`,
then generated help from schema descriptions and port docs.

### Translated node text

Put short translated strings in `locales/<locale>.json` beside the pack
manifest. Locale filenames are canonical lowercase tags such as `en`,
`pt-br`, or `en-x-pseudo`. A catalog has this shape:

```json
{
  "nodes": {
    "my-pack.shout": {
      "displayName": "Shout",
      "description": "Uppercases text.",
      "inputs": { "text": { "displayName": "Text", "doc": "Text to change." } },
      "outputs": { "text": { "displayName": "Text", "doc": "Changed text." } },
      "combos": { "mode": { "strict": "Strict" } },
      "messages": {
        "Text must not be empty.": "Please enter text.",
        "Use default text": "Use sample text"
      }
    }
  },
  "blueprints": { "starter": { "name": "Starter", "description": "Start here." } },
  "guides": { "getting-started": { "title": "Getting started" } },
  "searchTerms": { "my-pack.shout": ["uppercase"] },
  "removed": { "PerpNeg": "Perp-Neg is gone. Use the CFG guider." }
}
```

Every section is optional. Node and search-term keys must belong to the
pack's namespace and resolve to a node the pack publishes. Blueprint and
guide keys must resolve within the same pack. `removed` keys must be a
`from` name of one of the pack's `[[pack.removed]]` entries, and the value
translates that entry's note. A node's `messages` table uses
its declared validation `message` and `fixLabel` strings as keys, with the
translated strings as values. Both use the same per-string locale lookup;
no rule numbering or declaration changes are needed. Equal source strings
within a node share a translation, independent of rule order. Missing keys
fall back to the next catalog, then to the declared plain string. Source
keys may contain spaces and punctuation and are not identifier-length limited.
Translation strings, source keys and search-term arrays are non-empty.
Unknown fields, invalid JSON, symlinks, and catalogs above 1 MiB warn and
drop only that catalog; doctor reports a `docs.invalid` error. All catalogs together are capped at 16 MiB.

The schema lists surviving catalogs as
`packs[packId].locales[locale] = "sha256:<hex>"`; the field is absent when
the pack has no valid catalogs. Fetch exact catalog
bytes from `GET /api/packs/{packId}/locales/{digest}`. The digest is over
the source bytes, which the server returns unchanged with immutable caching
and ETag support. Frontends resolve each translated key independently:
exact locale, base language, another listed regional variant, pack default,
`en`, then the English schema text.

## Authoring nodes

A node is a class with two classmethods: `define_schema()` returning a
`NodeSchema`, and `execute()` taking and returning plain Python values.
You never see envelopes, fingerprints, transports, or placement - the
worker shim does all of that from your schema (hazard H9).

```python
from dinkster_api.v1 import Input, Node, NodeSchema, Output, TypeExpr


class Shout(Node):
    @classmethod
    def define_schema(cls):
        return NodeSchema(
            node_type="my-pack.shout",
            display_name="Shout",
            category="text",
            inputs=(
                Input("text", TypeExpr.concrete("STRING")),
                Input("times", TypeExpr.concrete("INT"),
                          required=False, default=1),
            ),
            outputs=(Output("shouted", TypeExpr.concrete("STRING")),),
        )

    @classmethod
    def execute(cls, *, text: str, times: int = 1):
        return cls.outputs(shouted=(text.upper() + "!") * times)


NODES = [Shout]
```

Facts that matter:

- **node_type is identity.** Namespace it with your pack name
  (`my-pack.shout`). It keys documents, caching, and replacement rules;
  renaming it is a migration (see replacement rules below).
- **Outputs are a mapping, never a tuple.** `cls.outputs(...)` is sugar
  that validates ids at the return site; returning a plain dict is equally
  valid.
- **execute() may be sync or async.** Declare plain named parameters
  matching your input ids; the shim only ever calls you with
  schema-declared inputs.
- **Type expressions**: `TypeExpr.concrete("INT")`,
  `TypeExpr.union("INT", "FLOAT")`, `TypeExpr.wildcard()`,
  `TypeExpr.variable("T", allowed=(...))` (same variable id unifies across
  ports), and `TypeExpr.list_of(element)` for typed lists, nestable
  (`list<list<INT>>`). Core atoms: `INT`, `FLOAT`,
  `core.bool`, `STRING` (constants `CORE_INT` etc. are exported).
- **Caching is automatic and on by default.** Results are keyed by schema
  signature + input fingerprints, never by node id or process (hazard H4).
  A side-effecting node opts out with `NodeSchema(idempotent=False)` - it
  then re-executes every run and is exempt from result reuse.
- **Absence (optional outputs)**: declare `Output(..., optional=True)`
  and return `cls.outputs(vae=ABSENT)` (or `AbsentOutput("reason")`) when
  there is deliberately no value. Inputs declare what happens when a linked
  value arrives absent via `Input(on_absent=...)`: `"skip"` (default
  for required inputs - your node becomes absent too), `"omit"` (default
  for optional inputs), `"accept"` (you receive `None`), or `"fail"`.
- **occupies** declares abstract resource kinds (`occupies=("gpu",)`) so
  the scheduler limits concurrency; it is a declaration, never code, and
  never joins cache keys.
- **Dynamic interfaces** (variable-arity ports) go through a body
  `Group`; membership is document state,
  elaborated once before execution. Most packs never need them - a
  data-dependent number of results is a `list<T>` value on one static
  output, not variable ports.
- **host_role** marks the one node the frontend inserts for a job, and the
  rows it wires: `host_role=HostRoleSpec("get-item", {"list": "list",
  "item": "item", "index": "index"})` for taking one item from a list, and
  `HostRoleSpec("make-list", {"items": "inputs", "list": "list"})` for
  making a list, where a part names a top-level input, output or input
  group. Composition refuses two served nodes with one role, as it refuses
  two packs declaring one node type. It is not `editor_role`, which picks
  the editor that draws a node and may repeat; neither joins the signature.

### Deprecation and replacement

Schemas carry structured lifecycle metadata, all additive and excluded
from signatures:

- `NodeSchema(deprecation=Deprecation(message=..., since=..., replacement=...))`
  renders a badge with your prose and a click-to-replace affordance.
- `NodeSchema(search_visibility="deprecated" | "hidden")` controls search
  listing independently; hidden nodes stay fully valid in existing
  workflows.
- `NodeSchema(replacements=(ReplacementRule(...),))` on the *successor*
  schema ships declarative migration rules (guarded cases, copy/value/link/
  constant mappings, enumRename/scale/field/prefix transforms). `enumRename`
  maps saved strings to strings or booleans. For a combo becoming a toggle,
  declare the old input in `ReplacementMigration` and give the same type one
  unconditional case mapping that input to itself by value with boolean targets.
  This updates only saved strings, including promoted overrides in the editor.
  Links stay wired and must supply a boolean. `prefix` prepends
  its fixed `text` string to a copied string and refuses non-text values. Rules are closed data,
  never code; the frontend auto-applies unambiguous ordinary replacements and
  offers ambiguous ones for review. `slot_variants` maps materialized combo or
  slot construct paths to literal declared keys. Source-dependent selections
  use guarded cases; ordinary input mappings carry slot connections. The
  planner resolves choices before elaborating the target, so `inputs` can
  address only paths active in the selected shape. A rule can attach
  `ReplacementMigration` with its historical inputs: source inputs that no
  installed schema declares, such as retired flat input IDs or the inputs of a
  foreign node it replaces. Doctor and the server validate all source and
  target references.
- A node type with no successor, one you removed or a ComfyUI node you do not
  port, gets a `[[pack.removed]]` entry with only `from` and `note`. The note
  tells the user what to use instead, and clients show it where the saved node
  cannot load. Declare one entry per name, so a ComfyUI name and your own
  removed id are two entries. The server ignores an entry, with a warning, when
  a pack serves that name or another rule already claims it.

  ```toml
  [[pack.removed]]
  from = "PerpNeg"
  note = "Perp-Neg was removed. Use the CFG guider with a negative prompt."
  ```

## Value types and codecs

Register pack-owned types in `register_types(registry)`:

Declare the type ids or namespaces you own in `[pack] type-namespaces`.
The default is your pack name. Claims are exclusive: registering a type
must fall under your claim, but referencing another pack's type in a schema
does not claim or register that type. Only publisher `dinkster` may claim
bare type or node ids and reserved namespaces. The standard selection lock
chooses default installations, not which publishers are official. Every
other publisher uses each pack's own pack-name prefix, for example
`my-pack.SEGS`, not `SEGS` or `IMAGE`.

Registry-installed packs use the registry's authenticated publisher record,
carried into registration by the installer. Only registry entries published
by `dinkster` receive reserved-namespace trust. Local-path and git installs
never receive that trust from a manifest's self-declared publisher.
An operator release with no authenticated principal keeps an empty publisher
in the install lock and receives no first-party privileges.

A shared type has one definition and one owner. Request promotion of a
widely shared concept to a bare built-in with an official codec in
`dinkster-values`. For a niche concept, one pack owns the prefixed type and
other packs list it in `[pack] uses-types` and reference it in their
schemas, without requiring the owning pack. A pack may register its own
storing for a listed type in `register_types` with `registry.register`; a
listed type it does not register uses the default codec (JSON for
JSON-shaped values, pickle otherwise). When the owning pack is installed,
its registration stores the type in every worker that uses it, and the
listing packs' registrations are set aside. Without the owner, the listing
pack whose canonical name sorts first stores the type for all of them, so
the choice is the same on every start. Only that pack's types registration
is loaded into the other packs' workers; if it cannot load there, values of
the type fail at that worker with both pack names and the error. Both packs
then share one module namespace, so if both put a top-level module of the
same name on the import path, values of the type fail the same way, naming
the module. A published pack exposes only its one import package, so this
can happen only with loose modules in a local source checkout. The storing
pack is chosen when a worker starts: after adding, removing or reloading a
pack that stores a listed type during development, restart the server. A
value stored by one pack's codec and read where another pack's codec is in
force fails before the reading node runs, naming both packs. Listing a type
claims nothing: only an id under another pack's name may be listed, and the
owner can be installed later at any time. Ownership restricts registration,
not reference: any pack may reference a registered type.

Built-in identities are reserved to the foundation pack by the shared type
module. An official codec provider implements that identity without taking
ownership; removing the provider does not retract the built-in identity.

Import built-in type constants from `dinkster_values.builtin_types` (or the
public `dinkster_api.v1` exports) rather than spelling socket ids in schemas,
validators, codecs or generators. Dinkster-specific built-ins use bare
uppercase names, for example `ASSET`, `CURVE` and `VIDEO`. Node ids,
widget tags and external ComfyUI protocol labels keep their own identities.
`core.absent` remains an internal execution envelope, not a socket type.

Do not use aliases or structural equivalence to share a type between packs.
The id selects the codec, cache fingerprint, literal coercion, and renditions;
there cannot be competing implementations for one shared concept. Use an
ordinary converter node between genuinely different types. Existing ComfyUI
compatibility bridges are not a pack-sharing mechanism.

```python
from dinkster_api.v1 import TypeRegistry
import json


def register_types(registry: TypeRegistry) -> None:
    registry.register(
        "my-pack.tally",
        encode=lambda obj: json.dumps(obj, sort_keys=True).encode(),
        decode=lambda data: json.loads(data),
    )
    registry.register_rendition(
        "my-pack.tally", "text", mime="text/plain",
        render=lambda obj: str(obj).encode(), default=True,
    )
```

- **Codec (`encode`/`decode`) is the boundary contract.** With a declared
  codec your values cross process/machine boundaries and cache to disk.
  Without one, a pickle fallback is used and doctor warns
  (`types.fallback-codec`): fine for prototyping, not for shipping.
- **Type ids are atoms** in the closed grammar `name | "list<" id ">"`;
  `<` and `>` are banned in atom names. List values are built structurally
  by the runtime - never register a `list<...>` id yourself.
- **Renditions** are how rich types become browser-renderable bytes for
  previews and frozen-run peeking: register kinds with MIME types, mark
  exactly one `default=True`. (Planned video convention: a static poster
  image is the default; playable containers are additional kinds.)
- **Optional TypeSpec hooks**: `fingerprint` (content hash; defaults to
  hashing encoded bytes), `meta` (small JSON facts like shape/length),
  `coerce` (normalize JSON-shaped literals into your runtime form at wrap
  time; must be idempotent), `inline` (declare a small scalar form for
  descriptors/event summaries - only int/float/bool/str survive the
  central policy).
- **Resource-backed types** (models living in a worker) go through
  `ResourceHandle` / `register_resource_handle_type`: the envelope crosses
  boundaries, the resource stays put.

## Reporting, logging, events

From inside `execute()`:

- `report_progress(step, total, text="decoding")` - progress units are
  whatever you count.
- `report_preview(data, mime="image/jpeg", width=..., height=...)` -
  encoded preview *images*, small (they cross every boundary between your
  node and the frontend).
- `report_event("my-pack.stage", {...}, blob=...)` - pack-defined events;
  names must be dot-namespaced, payloads JSON-representable.
- `report_value_diagnostic(code, data=None)` - persistent, nonblocking facts
  about output values, such as `media_format_fallback` with `requested`,
  `effective`, `outputId`, and `reason` details. Codes and details are
  extensible, not a media allowlist. Details must be JSON-representable and
  are snapshotted; `code` and `nodeId` are reserved keys in `data`.
  Unlike transient events, these records persist on successful outputs even
  without an observer, cross worker boundaries, and replay on cache hits
  through `value_diagnostics` with the current engine-supplied node ID.
  Awaited tasks and `asyncio.to_thread` inherit the invocation scope; calls
  outside execution or after the invocation ends are silent no-ops.
  Invalid arguments raise `ValueError`, and failed invocations retain no
  records. Do not use `report_event` for value diagnostics.
- `pack_logger("my-pack")` - a stdlib logger named `dinkster.pack.my-pack`:
  origin-tagged, host-controlled verbosity (`dinkster-serve --log
  dinkster.pack.my-pack=debug`). Logs are for humans; anything a frontend
  renders goes through `report_*`. Never install handlers, never print.

For a preserving media-format substitution:

```python
from dinkster_api.v1 import report_value_diagnostic

report_value_diagnostic(
    "media_format_fallback",
    {
        "outputId": "video",
        "requested": {
            "container": "mp4",
            "codec": "h264",
            "pixelFormat": "yuv420p",
            "channelLayout": "5.1",
        },
        "effective": {
            "container": "matroska",
            "codec": "ffv1",
            "pixelFormat": "gbrap16le",
            "channelLayout": "5.1",
        },
        "reason": "preserve_alpha_and_precision",
    },
)
```

The four format fields in `requested` and `effective` are strings or null
(`None` in Python). Requested null means unspecified; effective null means
not applicable. The format worker must preserve actual alpha, HDR sample
values, and channels, and use a capability error only when no preserving
output is possible. This helper reports the substitution; it does not
choose formats.

### Mirror declarations (frontend preview estimates)

A schema may declare that a client can compute an instant preview estimate
of the node's transform without a round trip:

```python
NodeSchema(
    ...,
    mirror=MirrorSpec(
        kind="expression",
        precision="bounded",
        tolerance=MirrorTolerance(relative=1e-12),
        grammar_version=1,
    ),
)
```

Facts that matter:

- **Presentation only.** The engine, scheduler, and workers never read
  `mirror`; mirrored results never become outputs or cached values, and the
  authoritative `execute()` result always replaces the estimate. Like
  `emits_previews`, `mirror` is excluded from the schema signature.
- **Kinds**: `"expression"` (the client re-evaluates the deterministic
  expression grammar; declare the `grammar_version` you were verified
  against) and `"glsl"` (inline GLSL ES 3.00 fragment shader in `source`,
  at most 16 KiB UTF-8).
- **Precision is a contract.** `"exact"` promises bit-identical IEEE-754
  binary64 results and is restricted to correctly-rounded operations
  (arithmetic, comparisons, sqrt, integer ops). Anything touching
  transcendentals or GPU rasterization is `"bounded"` and must declare a
  `MirrorTolerance` (`relative` for scalars, `per_channel` for images).
- **Declare only what is verified.** A mirror declaration is a parity
  promise; back it with vector coverage against the authoritative
  implementation (see `tests/fixtures/math_expression_v1.json` for the
  expression corpus shape) before shipping it.

### GLSL author and client integration

For a GLSL mirror, bind each image input `<id>` as `uniform sampler2D u_<id>`.
Declare `precision highp sampler2D;`: GLSL ES 3.00's default lowp sampler
precision affects texel reads even with highp floats. Read exact coordinates
with `texelFetch(u_<id>, ivec2(gl_FragCoord.xy), 0)` rather than relying on
filtering or wrap state.

Bind float, int and boolean inputs as `uniform float <id>`, `uniform int <id>`
and `uniform bool <id>`. Bind a combo as `uniform int <id>` containing the
selected value's index in its declared options. Draw one batch frame per pass
into a framebuffer with that frame's pixel dimensions. Channels beyond the
value's real channel count are unspecified; compare only real channels.

Render no estimate for inputs `execute()` would reject: mirrors model only
successful execution. Honor `MirrorSpec.applies` coverage before rendering.
Pin parity corpora to equal shader and execution dimensions. A preview can use
different dimensions, but output-pixel parameters such as blur radius then look
coarser or finer; do not interpret that presentation difference as execution
parity. Use bounded `tolerance.per_channel` for shaders: GLSL ES 3.00 does not
guarantee correctly rounded arithmetic, so `exact` generally overclaims.

For `OutputRepresents(rendition="decoded-image", ...)`, clients use the selected
still image after EXIF orientation, ICC-aware sRGB conversion and contiguous
RGB float conversion in `[0, 1]`. Do not include alpha masks, metadata, video
or audio in that rendition. Render only understood rendition kinds, and replace
estimates with authoritative results. See the
[schema declarations](../packages/dinkster-schema/src/dinkster_schema/model.py)
for coverage and validation. For a known-value output, preserve upstream
execution provenance when its input is connected; do not treat the displayed
pre-execution value as an estimate or a cached execution result.

## The import contract (what doctor enforces)

`dinkster doctor` is the pack linter; run it locally and in CI:

```bash
uv run dinkster-doctor path/to/pack        # human output
uv run dinkster-doctor --json path/to/pack # structured, for CI gating
```

It loads your manifest, statically scans sources, then imports your entries
in a disposable subprocess and reports what happened. Errors (publish
blockers): importing `dinkster_*` internals bypassing the api door
(`imports.private-module`, `imports.host-machinery`), importing another
pack implementation (`imports.pack-implementation`), unresolvable entries,
invalid schemas or replacement rules, duplicate node types, invalid
presentation icons (`presentation.icon-invalid`), invalid blueprints
(`blueprints.invalid`, `blueprints.duplicate-id`,
`blueprints.budget-exceeded`), or any unresolved `[pack.extension]` scope
(`extension.entry-unresolvable`). Warnings (drift):
unpinned requirements, import-time side effects (stdout output, thread
spawns), raw import-time logging, slow imports (> 2 s), codec-less types
that your own schemas put on edges, foreign-origin logging, and extension
contribution kinds or capabilities that no runtime consumer implements.

The rules exist because ComfyUI's ecosystem grew the opposite habits and
every host change became a breaking change. A pack that only uses
`dinkster_api.v1`, imports quietly, and declares codecs runs unchanged
in-process, in another venv, and on another machine.

## Running and testing

From your template clone, choose your permanent pack name and run the same
checks as its README:

```sh
uv run --no-project --python 3.12 tools/rename.py maple-text
uv sync --python 3.12
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv build --wheel
uv pip install --no-deps --reinstall dist/*.whl
uv run --no-project --python .venv python -m pytest -q
uv run --no-project --python .venv dinkster-doctor .
```

Tests call nodes directly over plain values; doctor runs independently.
For disposable submission and version-tag publication, follow the
[template README](https://github.com/Kosinkadink/dinkster-pack-template#publish)
and [registry submission guide](registry-submission.md).

To run a pack in an installed engine:

```bash
uv run dinkster-serve --pack path/to/dinkster-pack.toml   # isolated worker, repeatable flag
```

Each `--pack` runs in its own process and attributes its nodes on
`/api/nodes`. Add `--watch-packs` for live reload, boundary-cost diagnostics,
and cache-miss explanations while developing. This directory-based loop is
unchanged by managed source selection.

To try a committed pack branch in a release project instead, use
`dinkster source --root ROOT add https://github.com/OWNER/PACK --pack PACK_NAME
--ref BRANCH --yes`. Select a new ref with `source update --pack PACK_NAME
--ref OTHER --yes`; omit `--ref` to refresh its recorded branch. This builds a
new source snapshot rather than watching your author directory. The installed
engine, release base and unselected packs remain unchanged; the selected pack
must satisfy the target engine and dependency constraints. Status and history
show its unpublished identity and exact commit, and restore returns to the
previous software selection. See [managed pack sources](install.md#managed-pack-sources).

Install `dinkster-engine` and `pytest` alongside your pack, then use
`from dinkster_engine.testing import load_pack` in a module- or session-scoped
fixture. The context shares one real worker process and engine cache by default;
`in_process=True` opts out without changing test calls. Run a single node or
connect a graph in Python and assert decoded values and engine cache behavior.
See [the pack testing guide](pack-testing.md)
for a complete fixture and graph example. The helper installs without Torch;
CPU-only Torch is enough for tensor pack tests:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
pytest -m 'not accelerator'
```

Register one `accelerator` marker in your pytest configuration and mark
accelerator-only tests with `@pytest.mark.accelerator`, independent of vendor.
Ordinary CI runs the CPU tests; accelerator CI also runs the marked tests.

Direct classmethod tests remain useful for pure logic, but do not cover the
engine, cache, or process transport:

```python
def test_shout():
    out = Shout.execute(text="hey", times=2)
    assert out == {"shouted": "HEY!HEY!"}
```

Gate CI on `uv run --no-project --python .venv dinkster-doctor .` as its own step (see the
[template workflow](https://github.com/Kosinkadink/dinkster-pack-template/blob/main/.github/workflows/ci.yml)).
Don't import the doctor from your tests: tests live in the pack
directory, so they hold to the same one-door rule as the rest of your code,
with `dinkster_engine.testing` the explicit testing exception;
only `from dinkster_engine.testing import load_pack` is permitted, in `tests/`
and not in runtime node modules.
`dinkster_workers` remains host machinery. Doctor and the registry never run
node bodies. For golden-file testing of schema
wire output, encode with `schema_to_wire` (exported through
`dinkster_api.v1`) and compare committed JSON - the wire is self-describing
via its `schemaVersion` field.

## Legacy ComfyUI packs

Unported ComfyUI packs load through the compat layer
(`dinkster-serve --comfy-root <install> --legacy-pack <dir>`), quarantined in
one worker and attributed as `comfy.<pack>`. A legacy pack directory can
ship (or a user can drop in) a `dinkster-pack.toml` containing only
`[pack.presentation]` and/or `[[pack.blueprints]]` to get its own
badge/icon and starter workflows without being a loadable Dinkster pack (a
legacy blueprint references `comfy.<pack>.*` node types, which resolve
only while the compat worker has the pack loaded). Compat is a migration
on-ramp, best-effort by design (hazard H11); porting to a native pack is
the endorsed destination.

## Porting a legacy pack (`dinkster-port`)

`dinkster-port` turns a ComfyUI pack's declared schemas into a native pack
skeleton - the mechanical part of a port, done for you. Both node APIs
port: v1 `NODE_CLASS_MAPPINGS`, V3 `comfy_entrypoint`, and mixed packs
shipping both (the legacy *runtime* loads only a mixed pack's v1 half,
matching upstream ComfyUI's precedence, and flags the ignored V3 half;
porting covers both):

```bash
uv run dinkster-port path/to/legacy_pack --name my-pack \
    --comfyui-root ~/ComfyUI          # or DINKSTER_COMFYUI_ROOT
```

The legacy pack is imported in a disposable probe subprocess, never in
the CLI's process, under the ComfyUI install's own interpreter
(`--execution-python`, else `$DINKSTER_EXECUTION_PYTHON`, else
`<comfy-root>/venv/bin/python` - packs import torch and friends). For
v1 mappings the probe runs the same loader and translate.py rules the
compat worker runs, so the generated schemas can never drift from what
compat actually serves. For V3 packs it resolves the extension the way
ComfyUI's own loader does (`comfy_entrypoint` -> `on_load` ->
`get_node_list`) and converts each node's `Schema` object directly -
authoritative schema objects, never source regex.

What you get in `--out` (default `./<name>`): a `dinkster-pack.toml`, a
nodes module with one native `Node` class per translatable source node,
a `pyproject.toml`, a README with a porting checklist (listing each
node's source API), and a smoke-test suite. The output is doctor-clean
on day one. Schemas are faithful translations - recursive type
expressions, required/default handling, `list<T>` sockets for
IS_LIST/`is_input_list` nodes, category/display name, and `output_node`.
V3-specific declarations carry over to their Dinkster
equivalents: MatchType templates become type variables, Autogrow inputs
become input groups, `is_api_node` becomes `io_bound`,
`is_deprecated`/`is_dev_only` become deprecation metadata and hidden
search visibility, and per-socket tooltips become doc strings. Opaque
types are registered by the generated `register_types` only when their ids
are prefixed by the generated pack's name. Shared types retain their ids
and must be built-ins or listed in `uses-types`. Doctor reports unresolved
shared types and missing codecs for owned types as warnings until the port
lists those types and declares those codecs.

What you do NOT get is behavior: every generated `execute()` raises
`NotImplementedError` with a `TODO(port)` marker and carries the source
function's code as a reference comment. The tool refuses false
fidelity - v1 and V3 functions run against ComfyUI's runtime and would
fail in ways a silent copy would hide. Work the TODO markers, delete
the reference comments, run `dinkster-doctor` and the generated tests.

`--nodes A,B` ports a subset (unknown or untranslatable requested
names are an error, never a silent skip); nodes the translator skips
are listed with reasons and recorded in the generated README. A
non-empty output directory is refused without `--force`.
