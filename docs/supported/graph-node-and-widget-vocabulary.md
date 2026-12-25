## Graph, node, and widget vocabulary

- Saved graphs with retired node types apply declared replacement rules before
  validation and execution. Rules preserve mapped literal values, connections,
  helper-node links, dynamic-family order and nested region exports; optional
  source-signature guards refuse unrelated historical shapes. Saving a migrated
  graph records successor IDs so reopening does not apply the rule again.
  Admission refuses replacements that would drop live connections instead of
  silently executing downstream defaults. Stored choices participate in value
  guards and mappings. A copy between groups whose members are named
  differently is refused when the pack loads; a wire to a member the target
  lacks is reported on the node it feeds.
  Multiple declared rules for one retired ID are tried in declaration order;
  the first applicable mapping wins, including when an earlier target is absent.
  Currently served IDs are never reinterpreted. Native input reordering and
  defaulted additions need no replacement because values are keyed by input ID.

- The optional development pack provides CPU-only examples for type choices,
  counted output groups, rows shown by a formula, multi-combo, Markdown,
  palette, list and button widgets, switchable widget forms, described outputs,
  automatic values from a formula or a lookup, and image mirror estimates. It also supplies help, a guide, a blueprint
  that inserts an independent boundary subgraph, a saved pack preference,
  Chinese labels, and a separate template. See
  [Try optional node features](../dev-node-features.md).
- Input types: concrete, union, wildcard, variable, list, asset;
  scalar/list cardinality; required/hidden/lazy input flags
- Node schemas declare one body: a tree of inputs, outputs, states, sections,
  rows, groups, choices, type choices, described rows, notes, buttons and
  editor rows, checked when the pack loads and flattened into the inputs and
  outputs a run uses. Every row may declare its visibility as a boolean or a
  formula over stored values; `keys(group)` reads a group's current member keys
  in stored order, with an inactive group unknown rather than empty. The schema wire carries formulas, and frontend
  evaluation is not claimed here. An input may also declare itself read-only
  or disabled, with a reason, each a literal or a formula; these are layout
  only, so they never change a schema signature, a cache key or what a run
  receives.
- A button's `Call` step runs a pack function its node type declares, through
  `POST /api/node-functions/call`, with only the declared `writes` or file
  name. Arguments are checked against the function's annotations; an
  `AssetRef` parameter receives the picked file with the same verified-byte
  access as a lookup. The
  function runs in the pack's worker under its declared time limit (30 s by
  default, at most 600 s) and may report progress and a note and see Cancel
  through `CallContext`. An answer is at most 1 MiB and may set only the
  declared fields; a file is at most 64 MiB. Each user has 8 press calls under
  way and 60 new ones a minute on a backend. A pack function with a secret
  parameter is refused when the pack loads. A `Randomize` step names a number,
  a yes or no field, or a choice whose options the declaration writes; only a
  number takes `low` and `high`. Running a button's other steps is the
  frontend's and is not claimed here.
- An input may declare `automatic`: a formula or a lookup that works out its
  value while nothing is stored for it. It needs a default and a field type
  (whole number, decimal, text, choice or yes or no), and may not read values
  outside the run or another automatic field in a circle. When a run is
  queued the engine works each such value out before any cache lookup, uses
  the default when it cannot, and records the value used and whether it was
  worked out in the job and history. Its lookups go to the owning pack's
  worker side by side, equal calls once, within 10 seconds in all; a lookup
  that fails or has not answered by then gives the default. A lookup argument
  that names a file field is handed the picked file as an `AssetRef`, bound as
  the lookup route binds it; with no file picked the default is used. It never
  blocks a run. An `Upstream` automatic instead names a generation setting
  (prompt, negative prompt, seed, steps, cfg, sampler, scheduler or model) and
  one of the node's inputs, on an optional field of that setting's type with
  no default; the engine never works it out, so a run with nothing stored for
  it leaves the field absent. Finding the setting in the workflow is not
  claimed here.
- Backend choices can declare hidden presentation while retaining optionality
  and their complete option trees. The flag round-trips through the schema
  wire without changing execution choices. An optional choice declares no
  default. Frontend descendant visibility is not claimed here.
- Backend input groups can require only their first declared members, leaving
  later members optional. Missing initial required members remain validation
  errors even when later members are connected. Other groups retain their
  stored order and uniform requiredness. Frontend support is not claimed here.
- Replacement input-family copies can declare historical template input IDs
  without retaining a predecessor schema. Existing
  mappings without that metadata retain their wire shape. Historical same-type
  templates are distinct from the current node interface. This describes the
  backend declaration contract, not frontend migration support.
- Backend replacement input-family copies can explicitly map authored source
  order to target naming positions instead of preserving suffix IDs. The option
  composes with historical-template metadata; omitted options retain their wire
  shape. This is a declaration contract, not a claim of frontend migration support.
- First-party pack schemas declare one ordinary ComfyUI-class conversion rule.
  They do not retain migration rules for pre-split Dinkster documents or draft
  pack identities. Existing Dinkster fixtures must use the new node IDs.
- Batch Images, Batch Masks, Batch Latents, And, Or, Create List and Math
  Expression publish same-type rules for historical family member identities.
  Rules preserve the math expression and output identities, and identify the
  old flat boolean-family socket path. Node execution is unchanged. Automatic
  application requires a frontend that supports positional family migrations.
- Math Expression's named numeric inputs are connection-only sockets; the
  expression remains an editable text field.
- Convert Number's value and both bounding-box initialization inputs are
  connection-only sockets, retaining their accepted value types.
- Backend `list<*>` values retain independently typed child envelopes through
  ordinary worker and persistent-cache boundaries. Outputs collect existing
  typed values rather than guessing types from Python objects. Nested lists,
  child input conversion and resident-resource discovery retain each child's
  concrete identity; concrete `list<T>` remains homogeneous. Native CreateList
  concatenates scalar and list envelopes in authored member order, including
  sparse or out-of-order member names. Its canonical `input0` minimum and
  optional growth slots retain their authored identities. GetItemFromList
  selects an original typed child using a scalar index or the first list index.
- Backend schemas describe fixed positional tuples and select a position's
  type using a stored integer index. Tuple declarations round-trip through the
  schema wire contract.
  Tuple values retain independently typed child envelopes across worker and
  persistent-cache boundaries, including nested lists and tuples. Resource
  invalidation and device metadata projection inspect every position; persistent
  caches refuse tuples containing live resident references. Foundation tuple
  nodes collect independently typed connected values and select a position with
  a document-stored integer index, including negative indices. Graph validation
  rejects non-tuple sources and out-of-range indices at any region depth. Host
  preparation and COMBO checks inspect every position. This does not claim
  frontend editor or importer support.
- Required type choices with a closed variant list can bind their chosen
  variant type to shared input and output variables, including list and asset
  element types
- Widgets: asset, save-target, combo and multi-combo with optional labels,
  per-option info, and folder paths; static combo choices preserve strings,
  booleans, JSON-safe integers and finite floats without conversion. Integer
  choices outside -(2^53 - 1) to 2^53 - 1 are rejected. Multi-combo choices
  remain strings; boolean; number (number/slider/knob/gradientslider displays), string, color,
  curve editor and graph-native image compositor,
  pack-declared custom widget types with JSON parameters for frontend extensions;
  representations with schema defaults and optional user switching;
  schema-declared text completion sources with literal, formula, or lookup items,
  distinct opening text, insertion prefix/suffix, and detail labels;
  after-run modes fixed/increment/decrement/randomize;
  exact integer bounds from signed 64-bit minimum through unsigned 64-bit maximum
- Backend schemas accept number, string, boolean, and combo widgets on one-level
  lists of their matching primitive type, retaining numeric constraints and wire
  defaults unchanged. This schema support does not provide frontend list-value
  submission or scalar-to-list execution coercion.
- Backend color widgets accept scalar COLOR or STRING sockets, retaining the
  declared type and stored color text. Palettes, lists, and unions are rejected.
  This does not claim frontend COLOR editor support.
- Backend `json` values retain nested camera-view state across
  pack boundaries. This does not claim a camera editor or CreateCameraInfo node.
- Inputs can declare socketless presentation while retaining their type,
  widget, default and interface order, including nested combos and families.
  The flag defaults to false, conflicts with forced socket presentation, and
  does not change execution signatures. Frontend pin rendering is not claimed.
- Backend mount widgets present one scalar STRING mount id. Input adjacency
  hints name a sibling input without changing interface order or execution
  identity. This does not claim frontend rendering or native save-node support.
- Backend asset-selection widgets retain one source-named COMBO input; VAE
  selection also permits the existing ASSET carrier for real files. The public
  asset authority enumerates only exact granted kinds for VAE, Diffusers,
  input subdirectories and saved datasets. It resolves literals, same-root
  file pairs and contained directory subtrees without filesystem or library
  fallback. The options API returns names and shapes, not host paths.
  Explicit mount purposes persist in config and runtime grants; omitted kinds
  remain untyped and do not authorize source selections.
  This does not claim frontend picker support.
- Ordinary text-encoder ASSET inputs accept contained source-relative filenames
  through model-name preflight, with exact-kind root priority and existing
  verified or unverified file references. Traversal and escaping links refuse.
- FLOAT number descriptors, including one-level FLOAT lists, accept `round: false`
  for explicit no-round presentation, or a positive finite numeric precision.
  Omission leaves precision unspecified; false is distinct from numeric zero.
  This backend schema support does not claim frontend editor support.
- Backend number descriptors also accept the scalar union of exactly INT and
  FLOAT, in either order, with FLOAT constraint and rounding semantics. Socket
  types and numeric defaults remain unchanged, including with named widget
  representations. This does not claim frontend numeric-union editor support.
- Node schemas can declare presentation-only editor roles and JSON-safe custom
  widget descriptors. Clients use these declarations without matching node IDs;
  native video trim and crop declare their exact `VIDEO_EDIT` features.
- Values: INT, FLOAT, STRING, COMBO, BOOLEAN,
  core.absent, immutable `CURVE` with monotone-cubic default or explicit linear
  interpolation, stable-sorted points including duplicate positions and empty
  curves that evaluate to zero; the 4096-point limit applies only to curve
  preview renditions, not value transport. HISTOGRAM is a plain ordered integer
  list with no length or positivity restriction through shared structural
  transport. Ordered `dinkster.layers`, strict versioned `dinkster.compositor`,
  parametric `list<T>` and `asset<T>`
- Primitive values reject mismatched runtime types and noncanonical encoded
  payloads. INT retains large integer seeds; FLOAT accepts integers and finite
  floats but not booleans. Primitive values, HISTOGRAM and core.absent retain
  declared auxiliary asset dependencies without hiding assets in their payloads.
- CURVE transport validates its numeric structure before exposing received
  values, preserves shorthand source records and declared auxiliary asset
  dependencies, and does not impose the preview rendition's point limit.
- Integer, float, text, and boolean primitive nodes declare their exact output
  values before execution for downstream presentation. Text switches between
  single-line and multiline views; the legacy multiline type remains loadable
  but is hidden from node search.
- Foundation value operations: versioned scalar math expressions; comparison
  with numeric epsilon; lazy typed selection;
  variadic boolean logic; clamping; range remapping with easing curves; and
  deterministic seeded integer or float random values
- ComfyUI's If/Else Switch (`ComfySwitchNode`) opens as the Switch: a wired
  `switch` moves to Pick, a stored true picks the `on_true` branch and anything
  else the `on_false` branch, and the `output` wires move to Value. Only the
  selected branch executes; an unconnected selected input produces an absent
  output.
- Loop boundary validation rejects unmatched starts or ends, ambiguous nesting,
  body escape paths, and accumulation controls fed from their own body,
  including boundaries inside region bodies. Boundaries use
  `dinkster.utilities.start_loop` and `dinkster.utilities.end_loop`;
  bare ComfyUI class names must be translated before validation.
- Native loop boundaries expand simple counts, For ranges, and typed lists
  into run-local body occurrences. They carry values between iterations,
  collect final or accumulated results, and preserve nested occurrence identity.
  Absent termination dependencies still complete the loop; an absent collected
  output propagates absence instead of leaving the closing boundary waiting.
  Loops can read enclosing region ports, and pending regions can be inhibited.
- User-declared expression outputs with stable IDs, editable names, and
  independently selected integer, float, boolean, or string outputs
- Entry-list fan-out with edit-time output count and types. Each entry carries
  a literal value or selects an index from an optional input list; runtime
  list length does not change the output interface
- Foundation list operations: create, append, concatenate, repeat, reverse,
  slice, integer range, index, length, and cross product. Create and append
  preserve list-valued items as nested elements; concatenate flattens exactly
  one level; slice and range use Python bounds, ordering, and step behavior
- Foundation routing operations: lazy document-ordered or stable-name N-way
  selection and a typed-absence gate; named selection uses an ordinary
  promotable combo while links and execution retain stable family member IDs;
  unselected linked branches do not execute across local, isolated, remote,
  and region boundaries
- Foundation text operations: bounded scalar formatting; case, whitespace,
  slicing, replacement, padding, line, and section transforms; text tests and
  length; regular-expression matching, extraction, and replacement; typed and
  variadic joining; bounded splitting; strict and legacy JSON modes; and CSV
  parsing and emission
- Foundation conversion and curve operations: explicit scalar conversion with
  guarded lossy modes; curve construction, interpolation, uniform sampling,
  native curve editing with optional histogram previews,
  and strict numeric schedule parsing
- Role-labeled multi-stream values inside ordinary `comfy.LATENT`, with generic
  audio/video concat, separate, visual preview, and audio preview nodes
- Empty LATENT mappings remain present values through host transport and cache;
  nonempty LATENT mappings still require a samples entry
- Packs can import `LatentStream` and `MultiStreamLatent` from `dinkster_api.v1`
  without loading Torch or inference. These are the same ordered, role-labeled
  values returned by `materialize_latent`, with no wrapper or wire conversion.
- Asset-backed native Save/Load Latent with deterministic `.latent`
  safetensors, ordered multi-stream roles, VAE provenance hints, and safe
  stock ComfyUI single-latent import; legacy `LoadLatent` prompts resolve
  output-directory filenames to native assets and preserve the samples output
- Assets as identity (digest-addressed, not paths); media/image,
  media/audio, media/video, media/model3d, and data/latent source
  bindings; conventional model/checkpoint assets with ordered declarative
  component manifests; input/output/temp categories; deterministic single-file
  BitTorrent v2 descriptor derivation and validation with no networking
- Regions: Repeat over each-item lists or a count, with optional state and
  Until; bindings zip/cross/broadcast; outputs gather/compact/state/flatten/
  last, including generic body outputs whose type is fixed by linked concrete
  inputs. Gather keeps the place of a round that gave nothing, flatten
  preserves whole-output absence, and compact gathers only present round
  values in round order.
  Declared output nodes in a body execute each iteration, including nested
  regions containing output nodes. A region needs an exported output or a
  declared output node; sink-only regions need no dummy exported output.
  Lazy routing resolves independently for each iteration; unselected branch
  nodes and nested regions neither prepare nor execute.
  Each body exposes its immediate zero-based `$region.index`; an explicitly
  declared `index` port keeps its declared meaning for graph compatibility.
  Images, latents, conditioning, masks, audio, video, assets, strings,
  integers, floats, and pack-defined values use the same generic region path.
  Expansion and per-iteration start/completion events expose real occurrence
  progress. See [Loop regions](../loops.md).
