# Supervisor invariants (`dinkster-supervisor`)

- **Reachable Home during engine boot:** Keep Home responsive while an engine starts, following the engine listener through the engine-start callback without blocking on startup completion.
- **Safe pre-header proxy retry:** In `proxy_to_engine`, retry dropped safe (`GET` / `HEAD`) requests once on a fresh connection before response headers arrive; mutations and started streams remain strictly single-shot.
