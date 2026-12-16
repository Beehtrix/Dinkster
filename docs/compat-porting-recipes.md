# Compat porting recipes

Dinkster refuses ComfyUI execution behavior that cannot be translated
faithfully. These recipes show the corresponding explicit Dinkster constructs
for pack and workflow authors.

## ExecutionBlocker to Dinkster absence semantics

ComfyUI nodes may return an `ExecutionBlocker` to stop values from flowing
through downstream nodes. Dinkster represents the same conditional-gating
intent as an optional output that produces a `core.absent` value. The
downstream input declares how absence is handled with `on_absent`:

- `"skip"` (the default for required inputs) skips the downstream node and
  propagates absence through its outputs.
- `"omit"` (the default for optional inputs) calls the downstream node
  without that input.
- `"accept"` calls the downstream node with `None`.
- `"fail"` fails the run and names the absence origin.

Before, a ComfyUI node blocks its output when the condition is false:

```python
def gate(self, value, enabled):
    if not enabled:
        return (ExecutionBlocker("disabled"),)
    return (value,)
```

After, a Dinkster-native node declares an optional output and produces an
absent value. A required downstream input already has `on_absent="skip"`
by default; spell another policy explicitly when that is the intended
behavior.

```python
from dinkster_api.v1 import (
    AbsentOutput,
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
)


class Gate(Node):
    @classmethod
    def define_schema(cls):
        return NodeSchema(
            node_type="example.gate",
            inputs=(
                Input("value", TypeExpr.concrete("INT")),
                Input("enabled", TypeExpr.concrete("BOOLEAN")),
            ),
            outputs=(
                Output("value", TypeExpr.concrete("INT"), optional=True),
            ),
        )

    @classmethod
    def execute(cls, *, value, enabled):
        return cls.outputs(
            value=value if enabled else AbsentOutput("disabled"),
        )
```

This is a source-porting recipe, not automatic compat emulation. Raw
`ExecutionBlocker` payloads remain a loud compat refusal.

## Native list alignment: zip versus broadcast

ComfyUI implicitly maps an unflagged node over linked list inputs. When the
lists have different lengths, it repeats each shorter list's final element
until the longest list is exhausted. Compat translation preserves this
behavior: a mapped node with one element input uses `binding="zip"`, while a
mapped node with two or more element inputs uses `binding="broadcast"`.
Compat workflow users do not need to insert an alignment node.

Native graph authors choose the alignment policy explicitly:

- `binding="zip"` requires all element lists to have equal length.
- `binding="broadcast"` iterates to the longest list and repeats each
  shorter list's final element. Two lists `[1, 2, 3]` and `[10]` therefore
  bind `(1, 10)`, `(2, 10)`, and `(3, 10)`.
- `binding="cross"` binds the cartesian product instead of aligning by
  position.

All-empty broadcast inputs produce zero iterations. A mix of empty and
non-empty element lists fails loudly because an empty list has no final
element to repeat. Use an explicit alignment node before a zip map only when
the intended policy is padding, truncation, cycling, or something other than
repeat-final-element broadcast.

When an implicitly mapped ComfyUI node declares `OUTPUT_IS_LIST`, compat
preserves ComfyUI's flattening behavior: each invocation returns a list and
the Repeat region concatenates those lists in invocation order into one typed
list. Scalar outputs from the same mapped node are gathered normally. Pack
and workflow authors do not need a flatten rewrite for this shape.

## Graph expansion dispositions

ComfyUI's `expand` result can create runtime graph structure. The port
depends on what determines that structure:

- Workflow-deterministic expansion, such as a fixed-count loop, ports to a
  statically unrolled graph or an explicit Repeat region.
- Runtime-data-dependent expansion ports to a native Repeat region with state
  ports and an Until output when the algorithm can be expressed by its
  bounded state and round contracts.

The only region kind is `repeat` (`RegionKind` in
`packages/dinkster-graph/src/dinkster_graph/model.py`).
Compat does not currently translate `expand` payloads, execute arbitrary
runtime-generated subgraphs, or provide native plan compilation for all
workflow-deterministic expansion. Such payloads continue to refuse loudly;
pack authors must rewrite them using supported static graphs or regions.

Importers can see the refusal coming without over-refusing. The node catalog
exposes the risk on the schema wire as the `mayExpandGraph` capability flag,
classified exactly where the source allows and conservatively where it does
not. Compat translation flags:

- a V3 schema whose source `Schema` declares `enable_expand=True` (ComfyUI
  itself refuses a `NodeOutput.expand` without that declaration, so this is
  exact),
- a v1 function whose source statically returns a dict literal with an
  `expand` key,
- a v1 core node in the enumerated expander list recorded at
  `_CORE_EXPANSION_SOURCE_REVISION` in the compat translation source
  (regenerate the enumeration by grepping `nodes.py` and `comfy_extras` for
  expansion returns whenever the reference revision moves). At the reference
  revision `b5cc8830` (ComfyUI master at task start) the list is empty as a
  measured result: the one shipped expander there is the V3 `StartLoop` node
  (`comfy_extras/nodes_loop.py`, `enable_expand=True`), which the exact V3
  rule already flags; `EndLoop` and every other shipped node stay unflagged.

Every other translated node - delegated or dynamically built returns, and
custom-pack nodes the source inspection cannot classify - stays unflagged,
and the loud execution-time refusal is the safety boundary for that tail:
deterministic refusal before any output runs beats a blanket flag that would
silently disable whole workflow families. Ordinary Dinkster-native schemas
never declare the flag. Workflow import uses the declaration to refuse
unsupported structures deterministically before submission -
Dinkster-Frontend refuses a Generic Loop containing a flagged node with
`import.loop.runtimeExpansionUnsupported` - instead of discovering the
refusal mid-run. The flag is static capability metadata: reading it at import
time is a constant-time check with no runtime cost, and it never joins the
schema signature or cache keys.

Conversion limits for expansion classification:

| Source shape | `mayExpandGraph` | Before import | At execution |
| --- | --- | --- | --- |
| V3 schema with `enable_expand=True` | flagged | loop import refuses | loud CompatError if a payload still arrives |
| V1 function returns an `expand` dict literal | flagged | loop import refuses | loud CompatError |
| V1 core node in the enumerated expander list | flagged | loop import refuses | loud CompatError |
| V1 delegated/dynamic expand return, unclassifiable custom nodes | unflagged | loop import allows | loud CompatError if it expands |
| Any Dinkster-native node | unflagged | loop import allows | expansion cannot occur |

## Accept-all inputs require a declared family

Compat does not expose arbitrary `accept_all_inputs` kwargs. The one core
exception is ComfyUI's exact unnamespaced V3 `CustomCombo`: its frontend-authored
literal `option1..N` keys become members of a closed `options` family, bounded at
100 strings and required to be contiguous. `choice` and optional `index` remain
ordinary declared inputs. A custom-pack node or a changed `CustomCombo` shape
still refuses.

Pack authors should replace predictable extra keys with a body `Group`
whose member keys and bounds describe every accepted key. Runtime-open
names need a separately designed document-state contract; `**kwargs` alone is
not a schema.

## VHS meta-batching to region-windowed loading

VideoHelperSuite's `VHS_BatchManager` processes a long video in chunks of
`frames_per_batch`: it holds the load and encode generators open across
executions and auto-requeues the workflow until the loader is exhausted, so
only one chunk of frames occupies RAM at a time. Dinkster expresses the same
chunked processing with a region over frame windows; no requeue mechanism
exists or is needed, because the region executes every window within one
run. A Repeat region that carries state runs one window at a time, matching
VHS's strictly sequential residency; without state it dispatches windows
concurrently, which trades peak memory for throughput.

- Window list: compute per-window `start_time` values as a `list<FLOAT>`
  (for example `dinkster.curve.sample` over `[0, duration]`, or list and math
  nodes over a window index list). The source duration must be supplied by
  the author: `dinkster.load_video` reports the duration of the frames it
  loaded, not the container, and no node probes source metadata without
  decoding frames. A trailing window whose `start_time` is past the end of
  the source refuses ("video selection contains no frames"), so size the
  window list from the real duration rather than overshooting.
- Windowed load: inside the region body, `dinkster.load_video` takes the bound
  `start_time` plus a fixed `frame_load_cap` (and optional
  `select_every_nth`/`force_rate`). Each binding seeks the container and
  retains only its own window's frames, so each individual load stays under
  the 512 MiB decoded-frames limit no matter how long the source is. Without
  state, several windows may be decoded at once; with state, windows are
  decoded one at a time, like the VHS construct (the node cache may retain
  recent results until eviction).
- Per-window processing and gather: the body processes its window and the
  region gathers outputs in index order. Gather latent-space windows and join
  them with the latent concat nodes, or assemble per-window clips with
  `dinkster.video.assemble` and gather a `list` of encoded videos. Gathered
  outputs from every window are held until the region completes, so prefer
  compact per-window outputs (latents or encoded clips) over raw frame
  batches when the window count is large.

Two behavioral differences from the ComfyUI construct:

- Temporal quality: like VHS meta-batching, each window is a hard boundary
  for anything computed inside the region body. For denoising smoothness
  across windows, use sampling context windows (the engine-level windowed
  denoising mechanism), which meta-batching cannot express.
- Single-file output ceiling: `dinkster.save_video`/`dinkster.video.assemble`
  accept one materialized frame batch bounded by the 512 MiB input and
  1 GiB encoded output limits, while `VHS_VideoCombine` under a meta batch
  appends chunks to one open container indefinitely. Outputs beyond those
  limits must remain per-window clips today; Dinkster has no append-to-open-
  container encode surface.
