#!/usr/bin/env bash
set -Eeuo pipefail

if [[ ${EUID:-$(id -u)} -ne 0 ]]; then
  echo "Run this script with sudo/root, or install ffmpeg, git, git-lfs, build-essential, cmake and ninja manually." >&2
  exit 2
fi

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
  ca-certificates curl wget git git-lfs ffmpeg \
  build-essential cmake ninja-build pkg-config \
  libsndfile1-dev libgl1 libglib2.0-0 jq unzip
rm -rf /var/lib/apt/lists/*
git lfs install --system
