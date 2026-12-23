# Video behavior differences

## Local MPEG transport recordings

Load Video and Assets recognize `.ts`, `.mts` and `.m2ts` by 188-byte TS or
192-byte M2TS framing with a video PES start in the first 64 KiB. Audio-only
transport streams, TypeScript and recordings without that evidence are not
recognized as transport video. The original stays intact. Browser playback
uses the shared MP4 preview limits (120 seconds, 1024-pixel edge, 32 MiB).
Browsing does not infer duration from the last timestamp or count every frame.

Cuts decode sequentially from the start, so late cuts cost more. The video
clock unwraps 33-bit timestamps in decode order, allowing B pictures to arrive
out of presentation order. A backward decode timestamp or a discontinuity flag
on the video PES start joins the next epoch to the previous presentation end.
The same shift applies to audio from that byte boundary. Overlapping encoder
padding plays only once. An unmarked forward jump is indistinguishable from
a real gap and stays a gap. Breaks signaled only on other PIDs or inside a
PES, and audio crossing the break before its video marker, are ambiguous.

## Empty trim selections

Trim Video rejects an empty selection with `ValueError`, including a start
exactly at the source duration with duration zero. The shared VIDEO contract
does not represent an empty video. This is a failure-timing difference from
ComfyUI at `bc5f880dbdd43e426077f42ccec53bb577ffee9f`, not an empty-video
compatibility guarantee.

For a retained eight-frame, 4 fps source, the reference's `VideoFromFile`
window at start 2 seconds and duration zero decodes to a float32 frame batch
with shape `(0, 0, 0, 3)`, frame rate 4, and no audio or alpha. Saving that
window to MP4 raises `ValueError` because there are no decodable frames and
writes zero bytes. Native trimming rejects the window before downstream
decode or save. This observation covers component decode and save, not
preview rendering or the advanced trim node.

## Shared encoder policy for saved files

Crop and trim preserve the selected decoded frames. Saving those frames
through the shared writer can produce different decoded pixels from a
ComfyUI export because lossy encoding uses a different encoder policy;
lossy-export pixel identity is not a crop or trim parity guarantee.

The retained fixed-source probe for an eight-frame, 4 fps MP4
(`bc5f880dbdd43e426077f42ccec53bb577ffee9f`, input SHA-256
`446f89029d695bab37b6d4359d4920f6fd30c950251ce9d4e50ad0e5267a91fd`)
selected two frames at start -0.75 seconds for duration 0.5 seconds and at
start 0.25 seconds for duration 0.5 seconds. Both native selections exactly
matched the source windows under the same RGB24 decoder; saved exports
were not pixel-identical. This is a shared encoder-policy difference, not
a node-local encoder or a different trim boundary. The
[source probe receipt and scope ruling](https://github.com/Kosinkadink/comfy-vibe-station/issues/511#issuecomment-6476052610)
record the distinction. Preview rendering was not exercised.
