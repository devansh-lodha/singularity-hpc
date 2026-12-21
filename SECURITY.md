# Security Policy

## Scope and design principles

`singularity-hpc` is designed to let humans and AI agents interact with IIT Gandhinagar's Singularity Slurm cluster without granting raw remote shell access:

- All safety guards (path confinement, interactive command bans, QoS limit checks, ownership checks, and SHA-256 transfer verification) are enforced in locally tested Python code before SSH commands execute.
- No cluster credentials, passwords, or GitHub tokens are stored on Singularity or in repository configs.
- Local audit logs (`~/.local/state/singularity-hpc/actions.jsonl`) omit usernames and absolute remote paths.

## Reporting a vulnerability

If you discover a security bug in `singularity-hpc` (such as shell injection, path traversal, or a guard bypass), please report it privately via GitHub Security Advisories on this repository instead of opening a public issue.

If you observe a cluster-level configuration or infrastructure security issue on Singularity itself, please report it directly and privately to IIT Gandhinagar CSE (`office.cse@iitgn.ac.in`) or ISTF (`helpdesk.istf@iitgn.ac.in`) rather than posting cluster vulnerability details publicly.
