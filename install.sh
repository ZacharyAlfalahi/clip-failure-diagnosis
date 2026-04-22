#!/bin/bash
# Install all dependencies in the correct order.
# segment-anything and groundingdino must be installed with --no-build-isolation
# because their setup.py tries to subprocess-call pip during the build, which
# fails inside pip's default isolated build environment.

set -e

pip install -r requirements.txt
pip install --no-build-isolation \
    "segment-anything @ git+https://github.com/facebookresearch/segment-anything.git" \
    "groundingdino @ git+https://github.com/IDEA-Research/GroundingDINO.git"
