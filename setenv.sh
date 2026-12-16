#!/bin/bash

# Add python venv and activate
python3 -m venv ./venv
source ./venv/bin/activate

# Install required packages
pip3 install -r requirements.txt
pip3 install -r requirements_test.txt

# The harness's environment: .sph/venv (SPHarness/scripts/requirements.txt)
python3 SPHarness/scripts/harness_env.py --setup
