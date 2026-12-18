# Security policy

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately
through GitHub: open the repository's **Security** tab and choose
**Report a vulnerability**
(<https://github.com/tictacguy/Agamemnon/security/advisories/new>).

Include the commit you tested, the steps to reproduce, and what an attacker
can achieve. Fixes are developed in a private fork of the advisory and
published together with the advisory once a fixed version is on `main`.

## Supported versions

There are no releases yet. Only the latest commit on `main` receives fixes.

## Scope

- The HTTP server (`aga-serve`, `agamemnon serve`): every request is untrusted
  input.
- Model loading: safetensors shards, `config.json`, quantization manifests
  and tokenizer files. Treat model directories from unknown sources as
  untrusted input too.
- The command-line tools and the setup scripts.

Until you have reviewed your deployment, keep the server reachable only from
the local machine, or put it behind a reverse proxy that enforces
authentication, request size limits and timeouts.
