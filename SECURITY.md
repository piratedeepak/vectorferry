# Security

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use the private form instead:
[Report a vulnerability](https://github.com/piratedeepak/vectorferry/security/advisories/new). Only the maintainer sees it.

Say what you found, which version or commit, and how to reproduce it.

## What counts

vectorferry reads from one database and writes to another with the credentials you give
it. Problems worth a private report include:

- a password or token ending up in output, a log, the resume state file or a report
- a collection or table name from the source being run as SQL on the target
- a snapshot folder that makes `vf import` read or write outside that folder

## Keeping your own credentials safe

- `vf` prints connection strings with the password replaced by `***`. Check anything you
  paste into an issue anyway.
- The Chroma token is read from the `VF_CHROMA_TOKEN` environment variable so it does not
  land in your shell history.
- `.vectorferry/state.db` holds progress and the masked connection strings. It holds no
  passwords.
