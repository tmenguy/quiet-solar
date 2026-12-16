#!/bin/bash

# Add python venv and activate
python3 -m venv ./venv
source ./venv/bin/activate

# Install required packages
pip3 install -r requirements.txt
pip3 install -r requirements_test.txt

# The harness has its own environment, which its setup of a first task builds when it is missing.
echo "To build the harness's environment now: python3 SPHarness/scripts/harness_env.py --setup"
