#!/bin/sh
set -eu
python /verify.py /logs/agent/response.json /tests/expected.json /logs/verifier
