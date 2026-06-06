#!/usr/bin/env bash

set -e

WORKSPACE="./workspace/test_house_001"
IMAGE_PATH="$WORKSPACE/images"
colmap automatic_reconstructor \
  --workspace_path "$WORKSPACE" \
  --image_path "$IMAGE_PATH" \
  --quality medium \
  --data_type individual \
  --single_camera 1

echo "SfM reconstruction completed"
