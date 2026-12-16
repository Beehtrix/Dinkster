# Loop regions

Dinkster uses one typed region primitive, **Repeat**. It runs for the length
of its each-item lists or an ordinary INT input named by `countPort`, never
both. A count may arrive from an executing node. Zero gives no rounds; negative
and noninteger counts are refused. State ports pass each state output into its
matching state input on the next round; gathering the same body output exposes
the intermediate states as a scan. Optional `untilSource` is checked after each
round: true stops, absence means not yet. With Until, a count must be positive
and is the only limit. Exhausting it succeeds with `stoppedAtLimit: true`;
exhausting a list is an ordinary end. Rounds run in order with state or Until;
otherwise they run independently, and gathered outputs keep round order.
Any other region kind is refused as an unknown kind.

Element bindings are zip, cross product, or broadcast. Region outputs are
gather, compact, flatten, last, or state. Gather retains absent values, compact
omits them, flatten concatenates one list level, and last returns the final
body value or typed absence when no iterations run. Whole-region input absence
skips the body and propagates absence to every output.

Region body occurrences reuse ordinary cached results by default. A region may
instead require rerun behavior, which bypasses cache reads, writes, and
single-flight coalescing for every body occurrence. Nested regions apply their
own policy. Cached body occurrences remain distinct per loop iteration at every
nesting level and reuse that same occurrence across later workflow runs.

Ports are generic. The same region carries images, latents, conditioning,
masks, audio, video, assets, strings, integers, floats, and pack-defined value
types without a loop-specific codec. Native `list<T>` values preserve element
type, order, metadata, and exact payload content. State ports preserve one
typed value unchanged across iterations even when that value's payload is
heterogeneous or list-shaped; only an explicitly declared `flatten` output
concatenates `list<T>` values.

A region is itself the declared loop boundary in the graph contract. Its body,
typed ports, element and state roles, output modes, count and Until are
serialized inside the region entry and validated structurally. Boundaries are
not inferred from node names, implementation classes, or matching ports.

Runtime body IDs use `region[index]/node`. Nested regions extend the path at
each level. The server emits expansion, per-iteration start and completion,
region completion, and ordinary body-node lifecycle events. Event replay and
job history preserve these facts.

Inputs declared `seed=True` (schema wire `seed: true`) derive their stored or
queue-randomized integer seed from all enclosing round numbers, outermost
first. Names and after-run controls never identify seeds. Linked receivers
keep the arriving value. A compiler-inlined literal arriving across the frame
edge lists its input ID in the node's `fixedSeedInputs` to keep that value
unchanged too. After-run controls still apply once per run.

The derivation is release-stable. If every round number is zero, it returns
the stored seed. Otherwise SHA-256 hashes these bytes: the ASCII domain
`dinkster.round-seed.v1`, a NUL, the stored seed in decimal ASCII, another NUL,
and the comma-separated decimal round numbers. Interpret the digest as an
unsigned big-endian integer. For minimum `m`, maximum `M`, positive step `s`
(default 1), and offset `o` (default `m`), the first grid value is
`f = m + ((o - m) % s)`, the slot count is `(M - f) // s + 1`, and the result
is `f + (digest % slots) * s`. Seed fields declare static integer bounds and
an integer step/offset; finite ranges can naturally produce collisions.

For stored seed 7, range 0..65535 and step 1, paths (0), (1), (2), (3) give
7, 37824, 26238, 20600. Paths (0,0), (0,1), (0,2), (1,0), (1,1), (1,2) give
7, 7569, 17525, 19150, 64960, 15374. For stored 9, range 3..55, step 4 and
offset 1, paths (0), (1), (2), (3) give 9, 17, 9, 5. Run `automaticValues`
records carry `source: round-seed`, runtime node/input IDs, `roundNumbers`
and the actual seed, including finished rounds of a later failed run. Integers
outside the JSON-safe range use the ordinary `{"$int":"decimal"}` encoding.
