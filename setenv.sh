#!/bin/bash

# Add python venv and activate
python3 -m venv ./venv
source ./venv/bin/activate

# Install required packages
pip3 install -r requirements.txt
pip3 install -r requirements_test.txt

# The two harnesses' environments: .qs/venv (scripts/qs/requirements.txt) and
# .sph/venv (SPHarness/scripts/requirements.txt)
python3 scripts/qs/harness_env.py --setup
python3 SPHarness/scripts/harness_env.py --setup
