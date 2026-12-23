## Media I/O

- Record Audio advertises its on-node recording editor while retaining the
  existing audio asset input and decoded waveform output.
- All eight Load 3D viewport inputs advertise the 3D editor. Capture and
  metadata-only inputs keep their existing saved JSON values and file inputs.
  Isolated pack hosts accept authored viewport captures and canonical 3D file
  inputs using the receiving host's existing asset grants.
- Save Audio (Opus) uses its declared 128k quality when callers omit quality.
- Audio saves reject malformed, empty or non-finite waveforms and invalid sample
  rates before encoding. Encoded output supports mono and stereo channels.
- First-party utility lists transport whole IMAGE values between isolated
  workers without decoding their pixels in the utilities worker.
- Get Video Components preserves silent video frames and reports an absent
  optional audio output when the source has no audio stream.
- Node packs can publish produced bytes through the public
  `dinkster_api.v1.produced_output_scratch` writer selector. It uses the existing
  worker scratch and active job authority without granting mounted-file access.
- Create 3D File (from Mesh) exports the first mesh batch item as a GLB file,
  preserving padded counts, vertex attributes, PBR texture maps and material
  factors. The produced asset is readable across ordinary worker hosts and
  cached executions; empty meshes are rejected.
- Create 3D File (from Splat) exports the first valid-count-trimmed batch item
  as PLY with full spherical harmonics, or KSPLAT/SPZ with base color only.
  Empty splats are rejected and the input tensors remain unchanged.
- Native `BuildPoseFile` constructs animated GLB body meshes, bones, OpenPose
  and SCAIL rigs, or single-track BVH, as asset-backed FILE_3D values.
  It preserves track selection, frame gaps, camera translation, smoothing and
  external rig bind/skin data. Body meshes, bones and BVH require an external
  rig or a SAM3D model. Controlled CPU rig execution is tested; real-weight
  loading is not verified with the currently pinned inference release.
- Get Splat reads PLY, SPLAT, KSPLAT and SPZ file assets into a single Gaussian
  batch. PLY retains spherical harmonics; the other formats retain base color.
- Save 3D Model saves each nonempty mesh batch item as GLB with submission
  metadata, or copies a 3D file's primary bytes without changing its format.
  Filename prefixes target the output mount unless an adjacent mount is selected.
- Advanced 3D, splat and point-cloud saves preserve the original file and return
  viewport dimensions, camera and placement data. Explicit camera and placement
  inputs override authored viewport values without modifying them.
- Deprecated Preview 3D & Animation accepts granted filenames or canonical 3D
  files without saving a copy. It exposes the original file as a preview output
  and preserves optional camera and background values. Unlike ComfyUI's deprecated
  zero-output node, it declares these three outputs; rich preview composition
  from the sibling camera/background outputs is not verified.
- Authored `json` viewport values retain camera, transform and scene state.
  Image, mask, normal and recording captures carry existing granted asset
  identities, rebound to the receiving host, rather than filesystem paths.
  Omitted captures and an empty recording remain distinct authored states.
- Canonical FILE_3D values preserve original file formats and explicitly granted
  sidecar assets without converting containers or granting filesystem access.
  The public file loader retains selected source bytes and binds declared glTF,
  GLB and OBJ sidecars from explicit asset identities or the selected source's
  input/model3d mount grant. glTF resource URIs may encode spaces in contained
  filenames. OBJ material and texture declarations support continued lines;
  texture names retain spaces after material-map options or inside quotes.
  Declared adjacent files selected through model3d file inputs receive local host
  grants at submission, without a separate directory scan or indexing step.
  String-or-FILE_3D inputs bind legacy filename selections through those same
  grants and preserve canonical file values. Empty, null and `none` source
  selections normalize before asset validation without opening a file.
  Canonical file submissions validate their source identity, format and declared
  resources before queueing. Missing, undeclared and traversing resources fail;
  an empty selection produces no file. It never fetches external URLs.
  Format-specific sockets distinguish mesh, splat and point-cloud files.
  Generic and aggregate sockets preserve an empty format for consumers that
  detect the original container from its contents. Concrete format sockets
  require their declared format; conflicting explicit formats remain rejected.
  A JSON manifest rendition preserves the source and named resource identities
  when reading completed job outputs; local bindings remain host-granted rather
  than becoming content digests.
- Related-file exports can preserve complete nested filenames and source bytes
  in one uniquely numbered directory under an existing writable mount. The
  shared writer validates all names before publication, rejects case-insensitive
  and file/directory collisions, and records each file for immediate resolution.
  It never overwrites or independently renumbers a member. This shared writer
  operation is separate from the native 3D nodes' flat-file save behavior.
- Local asset bindings support byte reads for callers with local assets:read
  permission. Reads require a live grant and unchanged file revision; they do not
  index files, grant path access or advertise immutable caching.
  A worker selecting the same unindexed file can return its existing host grant
  without requiring a separate indexing step.
- Explicit mounted Save attachments reach execution results after host validation
  of the live writable mount, writer publication record, and exact file bytes.
  Custom targets and non-media files, including empty text files, are supported
  through both ordinary hosts. Failed invocations do not return kept artifacts;
  returning an ASSET without attaching it does not advertise a saved file.
  Structured save destinations validate received mount/prefix values before
  exposure and retain declared auxiliary references without granting write access.
  One invocation supports up to 4096 explicit saved-file attachments, including
  complete admitted image batches, subject to existing file and transport bounds.
  Mounted-file descriptors do not impose the encoded-preview byte limit on saved
  weights or other files; the host validates their actual bytes by streaming.
- Managed environments can select physical storage for optional saved-file previews
  independently of original saved files. Changing or resetting that selection
  preserves earlier preview locations and digest references without moving or
  deleting originals. Moving the managed environment preserves access to its selected
  preview storage. Missing assigned storage refuses managed startup rather than
  silently choosing another location.
- Explicit mounted saved files may carry their own optional encoded preview.
  Hosts with an asset vault can enable or disable lazy preview encoding;
  disabled calls do not invoke the encoder. Every admitted saved file remains
  eligible, up to 4096 per invocation, with a 16 MiB encoded-item limit and
  serialized file-backed staging rather than an in-memory batch of frames.
  Encoding or preview publication failure does not fail a valid saved file.
  Exact saved-file authority is still required, and associations survive worker
  transport, result caches, and backend presentation. Required standalone preview
  attachments retain their separate 64-item and aggregate-byte limits.
- Native image, mask, animation, audio, video, text, layer-document, model3D,
  splat, and conditioning savers explicitly attach their successful mounted
  publications. Save nodes require an active invocation attachment context;
  ordinary writer use outside a Save node does not advertise a kept result.
- Indexed video file selections remain references to their granted files,
  without input copying or an encoded-file size cap. Unindexed selections
  must be scanned before VIDEO admission. Decode working-set and produced
  output limits still apply.
- Shared editor values preserve plural pixel boxes with metadata, image-comparison
  and compositor state, and nested tensor-layer documents including optional
  masks, transforms, authored layer order, and canvas dimensions
- Native and Comfy compositor values validate encoded recipes before exposure
  and retain declared auxiliary asset references. Document digests bind edits to
  supplied layer documents, not filesystem access or asset retrieval. Cleanup
  remains disabled.
- Portable SAM3 track values preserve packed uint8 masks, empty object axes or
  absent masks, original dimensions, frame counts, optional scores, and structural
  metadata across worker boundaries
- Portable camera embeddings, motion tracks with optional visibility, and complete
  audio-encoder outputs preserve tensor dtype, shape and bytes, ordered layer
  sequences, sample counts and structural metadata across execution hosts and caches
- Portable `SVG` values retain immutable ordered raw byte streams, including empty
  and duplicate members, across execution hosts and caches without XML rewriting;
  consumers can open independent seekable streams without mutating cached bytes
- Portable IC-LoRA parameter mappings preserve source fields, ordering, and
  structural extras across execution hosts and caches
- Portable LOAD3D_CAMERA values preserve perspective and orthographic camera
  dictionaries, including position, target, zoom, camera type, optional camera
  controls, and structural extensions across execution hosts and caches
- Portable LOAD3D_MODEL_INFO values preserve ordered model positions, quaternions,
  scales, and structural extensions across execution hosts and caches
- Camera and model-transform values preserve explicit `None` metadata across
  execution hosts and caches, distinct from empty transforms or an absent output
- Camera and model-transform values offer JSON renditions for browser consumers,
  preserving complete camera fields and model order. Non-JSON extension data
  remains portable but makes the JSON rendition unavailable rather than dropping
  fields or substituting values
- Typed PNG, JPEG, GIF, and WebP image loading with EXIF orientation, ICC-to-sRGB
  conversion, alpha masks, bounded metadata inspection, and input- or
  output-category asset selection. Media outputs retain compact pixel or PCM
  storage with actual host-RAM byte accounting; ordinary typed consumers
  receive normalized float32 values at invocation, while inputs that declare
  compact-storage support receive the retained dtype unchanged
- GIF admission budgets one logical canvas for frame-at-a-time use while
  retaining encoded-size, dimension, structural-work and 4096-frame limits.
  Loading an entire animation as IMAGE still requires the separate batch
  working-set budget. Browser display uses bounded posters, MP4 playback and
  indexed frame renditions rather than decoding the original GIF animation.
  Single-frame GIFs display as stills. Missing or zero frame delays use 100 ms
  consistently for facts, playback, Trim and execution; positive variable
  delays stay unchanged. Metadata records the fallback-frame count separately
  in `gifTiming`. Stored originals and source-copy downloads stay unchanged.
- Public bound-image component decoding returns first-frame RGB float32 pixels
  or ordered frames with optional straight alpha under explicit source ownership,
  using the same PyAV precision, channel, alignment, and display-orientation
  handling as the ComfyUI reference without admitting still images as VIDEO;
  source bytes, dimensions and estimated aligned conversion working sets are
  admitted before conversion, with source length checked before opening the
  decoder. FFmpeg probing is not a hard allocation sandbox. PyAV's non-byte
  alignment graph rejects some small asymmetric inputs. Frame iteration does not
  accumulate a batch; consumers admit the memory of frames they retain separately
- Ordered animated and multipage image loading; pages with different dimensions
  from the first page are omitted from the batch
- Ordered mounted image saving to PNG, JPEG, or WebP; Save Image defaults to a
  selectable readwrite output mount under the local library, publishes the
  saved asset immediately, and returns its mounted virtual path; 8-bit and
  16-bit PNG mask I/O with explicit channel and polarity; non-publishing typed
  image previews
- Source-bound still-image mask painting with bounded pressure-sensitive paint
  and erase strokes, clear/invert commands, and transparency-alpha output
- Unified asset-backed ImageDocument v2 and `dinkster.layers`, with structural v1
  migration, complete/layer/mask rendering, isolated/pass-through groups,
  clipping, affine transforms, flips, z-order, canvas color, and
  enabled/inverted/combined raster masks;
  native, OpenRaster, and raster-subset PSD load/save, exact native OpenRaster
  reimport, editable standard layer visibility/opacity/integer offsets/blends,
  PSD groups and raster masks, and shared graph/workspace flattening with
  transparency masks. PSD export preserves 8-bit RGBA raster layers, names,
  order, visibility, rounded 8-bit opacity, integer offsets, supported blends,
  raster clipping, isolated/pass-through groups, and one raster mask per raster
  layer. Mask channel, inversion, and opacity are baked into grayscale coverage.
  Unsupported transforms, group geometry/masks/clipping, combined masks, canvas
  backgrounds, linear compositing, and grain extract/merge export as one merged
  layer with a warning. PSD text and smart objects are rasterized as ordinary
  layers on import; 16/32-bit channels and non-RGB color are converted to 8-bit
  RGBA. Vector masks are not preserved, effects are not rendered, and adjustment
  layers without raster pixels are refused. Each gap emits a warning. OpenRaster
  uses nearest 8-bit portable opacity values that Krita imports without downward
  truncation; the native extension preserves exact Dinkster 16-bit opacity
- Bounded animated PNG and WebP saving with frame-order, timing, loop, quality,
  compression, lossless, and alpha controls
- Asset-backed native video loading to IMAGE, optional AUDIO, fps, frame count,
  and duration, with rate, resize, start, frame-cap, and frame-selection controls
- VIDEO asset references cover nested clips, component and complete soundtracks,
  and declared timeline sources/resources. Conflicting sizes for one identity are
  refused; raw inline video cannot declare external dependencies. Cleanup remains disabled.
- Native video saving through PyAV: MP4/H.264 at 8 or 10 bits, WebM/VP9 at
  8 bits with optional alpha, WebM/AV1 and MP4/H.265 at 8 or 10 bits,
  ProRes including 4444 alpha, and lossless RGB/RGBA FFV1/MKV at 8 or 16 bits;
  AAC audio for MP4, Opus for WebM, PCM for ProRes, and FLAC for FFV1.
  Save Video accepts VIDEO with container, codec, ProRes profile, declared
  audio-layout preservation or explicit mono/stereo downmix, trim-to-audio
  or silence padding, optional finite integer or fractional CRF within the
  codec's range without rounding, and JSON metadata controls. It outputs the unchanged VIDEO
  plus the saved asset. Persisted frame-input savers migrate through deferred
  assembly while preserving codec settings and saved-asset output links.
  Component audio without proven sample coverage preserves finite VIDEO length
  and reports that shortest-audio trimming was not applied exactly.
  NVENC requests are refused until a hardware-encoder policy exists.
- Ordinary file encoding defaults to H.264 CRF 18 with the encoder's medium
  preset and no zerolatency tuning, or AV1 CRF 24 with SVT preset 8 and one
  logical processor without forced low-delay settings. Explicit CRF and
  microsecond/trimmed-source timestamp handling remain available; ordinary
  H.264 encoding disables B-frames independently of its quality settings.
- Opt-in unedited component-video encoding preserves source H.264/AV1
  quantization, color signaling, CRF defaults, optional H.264 preset, and
  thousandth-rounded encoded frame rates without changing component values.
  Explicit codec failures propagate without FFV1 substitution or resizing.
  Small AV1 inputs may succeed when the encoder supports them. Automatic
  PyAV conversion threading can produce nondeterministic pixels on small
  10-bit inputs; this path retains that source behavior.
- Value-level video operations on IMAGE batches and VIDEO values: frame
  windowing with skip, stride, and cap controls; exact nearest-tick frame-rate
  resampling matching native video loading; deferred assembly with optional
  audio, 8/10-bit precision, sRGB, HLG, and HDR PQ; disassembly to frames,
  optional audio, fps, duration, bit depth, and color space
- Native Trim Video and Trim Video (Advanced) select presentation-time
  windows, including tail-relative starts and strict duration checks.
  Component inputs encode with source defaults before selection; the
  advanced editor's zero window keeps its input unchanged.
  Empty selections fail immediately rather than producing an empty VIDEO;
  see [video behavior differences](video-deliberate-differences.md).
- Native Crop Video clamps and even-aligns a pixel rectangle, retaining the
  full frame for empty or full-frame selections. Component crops copy pixels
  without changing their precision, frame rate, or complete audio, but reset
  encoding color space to sRGB as in the fixed source. No-op selections keep
  their original color space;
  encoded inputs retain their source with composable lazy crops.
- Public `iter_video_pixels` yields edited, display-oriented float32 pixels
  with rational timestamps without accumulating the complete frame batch.
  Consumers that stop early close the iterator to release the decoder and
  source handle, and copy any selected arrays they retain. Iteration is forward
  decoding, not random access; it yields pixels only, not audio.
- VIDEO values retain an encoded source or deferred components, rational
  source probe facts, and ordered lazy trim, crop, scale, and restricted
  identical-codec concat edits. Info and lazy edits do not decode frames.
  Public `concatenate_video` accepts one to 100 ordered VIDEO values, encodes
  component inputs to MKV, preserves compatible encoded inputs, and supports
  one optional complete AUDIO soundtrack. Later trims select the matching
  soundtrack window; explicit audio replaces nested inherited soundtracks
  in both playback and serialized identity.
  Native Concatenate Video accepts one to 100 ordered VIDEO list family
  members with an advanced codec choice and optional complete AUDIO soundtrack.
  Decoded source trims select half-open stream-tick windows while retaining
  rational timeline bounds and independent audio sample windows.
  Encoded sources can be MP4, MKV, MOV, WebM, AVI, or GIF. Source-copy saves
  preserve original bytes; exact closed packet cuts use stream copy and
  other edits transcode frame-at-a-time. Alpha and source precision are
  retained through a preserving CPU format fallback with requested/effective
  diagnostics when a format preference is incompatible. Actual encoder
  inability remains a capability error; alpha is never silently discarded.
- Source-only video timeline documents with lazy `VIDEO` rendering,
  lossless OTIO JSON import/export, declared asset bindings, clip-level
  VIDEO_EDIT preservation, track composition, transitions, retiming, bounded
  audio mixing, CURVE parameters available in core-only registries, and
  deterministic CPU text effects
- OTIO JSON import/export on CPython 3.14 Linux x86_64 and Windows x64 uses
  prebuilt native wheels; installation needs no local OpenTimelineIO build.
- Streamed media uploads and video encoding with explicit upload, decoded
  frame, decoded audio, and encoded output limits
- Native VOID optical-flow-warped noise with 16 latent channels, even temporal
  lengths, spatial resizing and batch replication. Controlled CPU coverage does
  not certify real-model optical-flow quality or GPU parity.
- Native Comfy packs exchange portable VIDEO and VIDEO_EDIT values without
  requiring the media I/O pack. Native Load Video accepts a single indexed,
  granted video asset and retains its encoded source without copying it or
  decoding frames. Revoked, changed, or unindexed local selections fail before
  admission; the original file remains unchanged.
- Bounded frame-record export to GIF (Pillow or FFmpeg dithering), animated
  WebP, 8/16-bit APNG with alpha, and ZIP PNG sequences; variable frame
  durations, animation loops, workflow metadata, and declared-count checks
- PNG/APNG workflow metadata readable by ordinary image metadata readers
- Native optical-flow loading from granted RAFT-large checkpoint assets, with
  safe state-dict loading, float32 evaluation and ordinary resident model transport;
  controlled CPU loader coverage does not certify real-model optical-flow quality
- Native Save WEBM exports IMAGE sequences as VP9 or 10-bit AV1, retaining
  VP9 RGBA transparency, fractional frame rates and submitted workflow metadata,
  with default or selected writable output mounts and unchanged image output
- Native saver format fallback reports requested/effective choices through
  nonblocking value diagnostics, including isolated-worker execution
- Asset-backed native audio loading to AUDIO (first audio stream of audio or
  video containers), including audio-only Opus/Vorbis WebM and AAC M4A uploads
  classified from their track metadata; Record Audio decodes a canonical recorded
  file identity to AUDIO through ordinary in-process and isolated hosts;
  silent-audio construction with declared
  duration, sample rate, and channel count; and typed audio preview. Value discovery
  advertises versioned waveform PNG and bounded WAV window renditions with
  explicit batch selection, normalized selectors in cache identity, and
  structured invalid or unavailable responses. Waveforms use fixed colors
  without antialiasing or labels
- AUDIO asset references include nested concatenated sources. Encoded admission
  rejects missing external references and conflicting byte sizes for one identity;
  inline-only audio has no external asset dependency. This does not enable cleanup.
- Native audio saving through PyAV: FLAC, MP3 with V0/128k/320k quality, and
  Opus with 64k-320k bit rates and 48 kHz coercion of unsupported rates; one
  ordered published asset per batch element under a mounted save target
- Native ComfyUI audio nodes include Trim Audio Duration, Split Audio Channels,
  Adjust Audio Volume, Audio Equalizer (3-Band), Empty Audio with rounded sample
  counts, Empty MiniMax Music3 Latent Audio with frame-aligned duration and batching,
  VAE Encode Audio, VAE Decode Audio, tiled VAE Decode Audio, LTXV Audio VAE Encode,
  LTXV Audio VAE Decode, Empty LTXV Latent Audio, and Get Audio Latent Size for
  audio and joint AV latents, plus LTXV audio/video latent concatenation and separation.
  Value-level audio operations on AUDIO values include duration trimming with
  negative-from-end starts, stereo channel split and mono join, before/after
  concatenation, add/subtract/multiply/mean merging with peak normalization,
  decibel gain, fade in/out with linear or cosine curves, and a three-band
  shelf/peaking equalizer; mixed sample rates are matched through
  libswresample. Native ComfyUI join, concatenate, and merge nodes
  materialize bounded AUDIO values, match the lower sample rate to the higher
  rate, and preserve ComfyUI channel, trimming, padding, and normalization
  behavior
- Native bound-checkpoint Audio Encoder loading, audio conditioning through
  AUDIO_ENCODER_OUTPUT, and SheetSage2 music transcription to ordered ABC
  strings in melody-only or full melody-and-chords mode
- Audio amplitude-envelope extraction to a per-video-frame float list and
  editable time-aligned CURVE (the audio-reactive replacement path):
  band-limited FFT magnitude with avg/max/sum aggregation at a chosen frame
  rate, optional peak normalization (silence yields zeros), inversion, and
  deterministic peak retention within the CURVE point budget; linked editors
  can retrieve the exact executed interpolation and points within that budget
- Native text saving to mounted targets as UTF-8 without platform newline
  translation: txt, csv, md, and json formats with ComfyUI-matching JSON
  pretty-printing and a bounded output size
- Server-side audio recording and single-frame webcam capture through
  deployment-injected capture providers with device discovery, declared
  rate/channel/resolution capabilities, typed permission/not-found/
  cancellation/timeout failures, bounded duration and byte budgets, and no
  device access during schema discovery; device inputs are refreshable
  dropdowns that enumerate the provider's devices on demand, with empty
  still selecting the first available device
- Lazy per-request choice providers as a pack capability: a pack's choices
  entry can name a callable that the server invokes only when the editor
  fetches or refreshes that combo route, never at composition or startup
- GLB 3D model assets through Load 3D Model, Save 3D Model, and Preview 3D
  nodes carrying validated raw GLB bytes as `dinkster.model3d`
- Gaussian splat assets through Load Gaussian Splat and Save Gaussian Splat
  nodes: `SPLAT` batches of activated world-space gaussians with
  binary little-endian PLY interchange byte-compatible with ComfyUI's
  splat PLY files. Shared inference and media packs preserve optional per-item
  counts, empty Gaussian tensors and floating dtype across ordinary worker
  boundaries; live tensors retain their device and storage. Empty splats can
  be loaded from zero-vertex PLY files and cross workers, but cannot be exported
  to PLY.
- Get Splat Count reports the total valid Gaussian count across a SPLAT batch,
  honoring optional per-row counts and preserving the input splat value.
- Native ImageOnlyCheckpointSave exports model, vision encoder and VAE weights
  to a selected writable mount, preserving checkpoint metadata and reserved
  counter names, and reports the host-validated saved file in execution results.
  Controlled CPU weights exercise serialization; real-model loading and GPU
  parity are not certified.
- Native VOIDSampler supplies the node-defined alpha-space DDIM sampler for
  the existing custom-sampling path, without ordinary KSampler noise scaling.
  Controlled CPU schedules cover the numerical contract, not real-model or
  GPU output parity.
- Native VOID quadmask quantization and spatial dilation, inpainting
  conditioning with even temporal latent lengths, and precomputed warped
  noise sources. Controlled CPU encoders cover mask/video conditioning and
  source preservation; real-model and GPU output parity are not certified.
- Native Transform Splat translates, rotates, and scales canonical SPLAT
  batches. Nonuniform scaling reshapes Gaussian covariance; opacity,
  spherical harmonics, and per-item counts are preserved.
- Native Merge Splats concatenates valid Gaussian rows in input order, pads
  spherical harmonics to the highest degree, and retains unequal batch-item
  counts with zero-padded rows. Its first two splat sockets are required;
  additional authored sockets are optional.
- Native Create Video assembles IMAGE frames, rational frame rate and optional
  AUDIO as a VIDEO, retaining component storage until explicit encoding.
  Bit depth and sRGB/HLG/PQ color choices are retained; optional immediate
  H.264 or AV1 encoding uses source quantization, color and encoder defaults,
  rounding only the encoded frame rate to a thousandth. Get Video Components
  extracts bounded frames, audio and presentation facts from component or
  encoded VIDEO values through ordinary in-process and isolated hosts.
- Native Save Video publishes a mounted MP4, MKV, or WebM asset while
  returning its input VIDEO unchanged. Nested container, codec and CRF
  controls select the public writer; component inputs use source encoding
  defaults. Filename-prefix formatting, output mount selection and submitted
  workflow metadata use the common mounted-output boundary. Encoded-input
  re-encoding retains the canonical writer policy, not an export-equivalence
  guarantee against the source encoder.
