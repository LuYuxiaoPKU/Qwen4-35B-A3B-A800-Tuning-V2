#!/bin/bash
# kernel-iter probe shim: runs the HC Triton probe with the venv-q4 python (triton 3.8 + torch 2.14).
exec /data/q4/.venv-q4/bin/python /data/q4/ki_hc_probe.py "$@"
