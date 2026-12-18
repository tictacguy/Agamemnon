# Changelog

Notable changes to Agamemnon. Newest first.

## Unreleased

### Breaking changes

- **The HTTP server listens on `127.0.0.1` by default** (it used to listen on
  `0.0.0.0`). To serve other machines, pass `--host 0.0.0.0` and set
  `AGA_API_TOKEN`:

  ```bash
  AGA_API_TOKEN=<token> agamemnon serve balanced --host 0.0.0.0 --port 8080
  ```

- CORS is off by default. Pass `--cors-origin <origin>` to allow browser pages
  from that origin.
- `POST` requests must use `Content-Type: application/json`.

### Security

- Optional bearer token (`AGA_API_TOKEN`). The server warns at startup when it
  listens on a non-local address without one.
- Limits on request size, JSON nesting, request time, open connections, queued
  requests, `max_tokens` and prompt length. Invalid sampling options are
  rejected with a 400.
- When bound to loopback, requests must be addressed to a loopback host name.
- The server survives clients that disconnect while a reply is streaming.
- Chat message content is tokenized as plain text, so it cannot inject chat
  template markers. `/v1/completions` keeps the raw prompt, special tokens
  included.
- Error responses are valid, escaped JSON and do not echo internal exceptions.
- Model files are untrusted input. At load time the engine now checks:
  - every safetensors header: size, offsets, shapes, dtypes and byte counts;
  - `config.json` dimensions, against sane bounds;
  - every tensor the forward pass reads, including expert scales, zeros,
    codebooks and FSE offset tables, against the shapes the config implies.

  A corrupted or mismatched checkpoint now fails with a message naming the
  tensor, instead of crashing or reading outside the file.
- The tiktoken tokenizer runs in O(n log n) on long words (it was quadratic).
  Inputs with runs of more than 4096 bytes and no whitespace can now tokenize
  slightly differently at the 4096-byte cut. All other text is unchanged.
