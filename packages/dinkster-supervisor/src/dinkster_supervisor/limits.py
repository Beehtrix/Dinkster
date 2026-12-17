"""Supervisor ingress and environment acquisition byte limits.

Buffered job submissions and accepted responses are bounded so routing facts
can be validated without unbounded memory. WebSocket frames and the fan-out
queue are bounded to protect event forwarding. ``client_max_size`` protects
supervisor-owned buffered endpoints; proxied uploads stream through
``request.content`` and are governed by the destination engine instead.
"""

from dinkster_values import ENGINE_EVENT_FRAME_LIMIT_BYTES, ENGINE_EVENT_QUEUE_LIMIT_BYTES

MEBIBYTE = 1024 * 1024

INGRESS_CLIENT_MAX_SIZE_BYTES = 16 * MEBIBYTE
INGRESS_ACCEPTED_RESPONSE_LIMIT_BYTES = 4 * MEBIBYTE
INGRESS_EVENT_FRAME_LIMIT_BYTES = ENGINE_EVENT_FRAME_LIMIT_BYTES
INGRESS_EVENT_QUEUE_LIMIT_BYTES = ENGINE_EVENT_QUEUE_LIMIT_BYTES

ENVIRONMENT_STREAM_CHUNK_BYTES = MEBIBYTE
ENVIRONMENT_METADATA_LIMIT_BYTES = 8 * MEBIBYTE

SECURITY_FEED_LIMIT_BYTES = 32 * MEBIBYTE
