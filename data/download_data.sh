#!/usr/bin/env bash
# Downloads a USC-SIPI image volume into data/ (TIFF images).
#
# Usage: data/download_data.sh [aerials|misc|textures]   (default: aerials)
#
# "aerials" is 38 high-altitude aerial photos (mostly 1024x1024 colour,
# one 2250x2250), about 86 MB. If the lab blocks the download, fetch the
# archive on your own machine from https://sipi.usc.edu/database/ and
# upload it into data/, or run the program with --synthetic N instead.

set -euo pipefail
cd "$(dirname "$0")"

VOLUME="${1:-aerials}"
URL="https://sipi.usc.edu/database/${VOLUME}.tar.gz"
ARCHIVE="${VOLUME}.tar.gz"

if [[ ! -f "$ARCHIVE" ]]; then
  echo "Downloading $URL ..."
  if command -v wget >/dev/null 2>&1; then
    wget -O "$ARCHIVE" "$URL"
  else
    curl -fL -o "$ARCHIVE" "$URL"
  fi
fi

mkdir -p "sipi_${VOLUME}"
tar -xzf "$ARCHIVE" -C "sipi_${VOLUME}"
rm -f "$ARCHIVE"
echo "Extracted $(find "sipi_${VOLUME}" -type f | wc -l) files into" \
     "data/sipi_${VOLUME}"
