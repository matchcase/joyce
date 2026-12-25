# Security Policy

## Supported versions

Joyce is an early-stage research project. Security fixes are applied to the
latest `main` only; there are no long-term support branches.

## Reporting a vulnerability

Please **do not** open a public issue for security-sensitive reports.

Instead, use GitHub's [private vulnerability reporting](https://github.com/matchcase/joyce/security/advisories/new)
or email the maintainer at shahsarthakw@gmail.com. Include a description, steps
to reproduce, and the potential impact. You can expect an initial response
within a reasonable time, and we'll coordinate a fix and disclosure with you.

## Scope notes

Joyce runs model inference and can dispatch **tool calls** (see `joyce/tools/`).
Tools you register execute with the privileges of the running process; only
register tools you trust, and be cautious exposing the harness to untrusted
input. The data pipeline talks to third-party APIs (DeepSeek, Hugging Face);
keep your API keys in `.env` (which is gitignored) and never commit them.
