#!/usr/bin/env bash
set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
DOCKER_IMAGE_TAG="example_algorithm_sanity-check"

INPUT_DIR="${SCRIPT_DIR}/test/input"
OUTPUT_DIR="${SCRIPT_DIR}/test/output"

# An example of stacked 4D volumes containing multiple studies was provided for the sanity check.
#   Bone reconstruction (KF) should be here: "${INPUT_DIR}/interf0/images/stacked-head-non-contrast-ct-bone-recon/batch{batch_id}__bone.mha"
#   Soft tissue reconstruction (WT) should be here: "${INPUT_DIR}/interf0/images/stacked-head-non-contrast-ct-soft-tissue-recon/batch{batch_id}__soft.mha"
#
# The two geometry sockets (JSON, not under images/) are already provided as
# sample data for batch 0091 at:
#   "${INPUT_DIR}/interf0/stacked-head-non-contrast-ct-bone-reconstruction-volume-geometry.json"
#   "${INPUT_DIR}/interf0/stacked-head-non-contrast-ct-soft-tissue-reconstruction-volume-geometry.json"
# If you swap in your own sample batch .mha files, replace these with the
# matching geometry for that batch too (or your local test will crop/orient
# the sub-volumes using the wrong geometry).

# ── Build ─────────────────────────────────────────────────────────────────────
echo "=+= (Re)build the container"
source "${SCRIPT_DIR}/do_build.sh"

# ── Clean output ──────────────────────────────────────────────────────────────
DOCKER_NOOP_VOLUME="${DOCKER_IMAGE_TAG}-volume"

if [ -d "${OUTPUT_DIR}/interf0" ]; then
    chmod -f o+rwX "${OUTPUT_DIR}/interf0"
    docker run --rm \
        --platform=linux/amd64 \
        --quiet \
        --volume "${OUTPUT_DIR}/interf0":/output \
        --entrypoint /bin/sh \
        "$DOCKER_IMAGE_TAG" \
        -c "rm -rf /output/* || true"
else
    mkdir -p -m o+rwX "${OUTPUT_DIR}/interf0"
fi

docker volume create "$DOCKER_NOOP_VOLUME" > /dev/null

cleanup() {
    docker run --rm \
        --platform=linux/amd64 \
        --quiet \
        --volume "${OUTPUT_DIR}/interf0":/output \
        --entrypoint /bin/sh \
        "$DOCKER_IMAGE_TAG" \
        -c "chmod -R -f o+rwX /output/* || true"
    docker volume rm "$DOCKER_NOOP_VOLUME" > /dev/null
}
trap cleanup EXIT

chmod -R -f o+rX "$INPUT_DIR"

# Model weight paths
#   Below, specific model weights files are mounted into /opt/ml/model/ inside the container at runtime.
#   You could alternatively mount a whole directory.
#   But whatever you do here, it should replicate the structure of your .tar.gz model weights 
#     tarball that you will upload to the Grand Challenge platform.
MODEL_PART1="/some/path/to/model_weights1.pt"        # <-- TODO(participant): path to your weights
MODEL_PART2="/some/other/path/to/model_weights2.pt"  # <-- TODO(participant): path to your weights

# ── Run ───────────────────────────────────────────────────────────────────────
echo "=+= Doing a forward pass"
# Important: the container will not have network access on the Grand Challenge platform!
#   Simulated here with `--network none`.
docker run --rm \
    --gpus all \
    --platform=linux/amd64 \
    --network none \
    --volume "${INPUT_DIR}/interf0":/input:ro \
    --volume "${OUTPUT_DIR}/interf0":/output \
    --volume "$DOCKER_NOOP_VOLUME":/tmp \
    --volume "${MODEL_PART1}":/opt/ml/model/model_weights1.pt:ro \
    --volume "${MODEL_PART2}":/opt/ml/model/model_weights2.pt:ro \
    "$DOCKER_IMAGE_TAG"

echo "=+= Output:"
cat "${OUTPUT_DIR}/interf0/radiology-text-reports.json"
echo ""
echo "=+= Save this image for uploading via ./do_save.sh"
