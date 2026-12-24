#!/bin/bash
# Harbor copies this file into `main` only after the agent ends.
answer=$(cat /app/answer.txt)

if [[ ${answer} == "CHG-102" ]]; then
	echo 1 >/logs/verifier/reward.txt
else
	echo 0 >/logs/verifier/reward.txt
fi
