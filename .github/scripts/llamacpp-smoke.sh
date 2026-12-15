#!/usr/bin/env bash
# Start one of Tomecast's llama.cpp builds on another Linux system, in a container, and check
# that it reads an image: a tiny vision model (tinygemma3, 47 MB, which llama.cpp's own tests
# use) must name what's in two small pictures the way it does with upstream's build.
#
#   llamacpp-smoke.sh IMAGE VARIANT ENGINE MODELS
#
#   IMAGE    the container image, e.g. almalinux:9
#   VARIANT  cpu or vulkan
#   ENGINE   the extracted tarball
#   MODELS   a folder with tinygemma3-Q8_0.gguf, mmproj-tinygemma3.gguf, 11_truck.png and
#            91_cat.png (see llamacpp-build.yml for where they come from)
#
# Environment:
#   VULKAN_PREP    (vulkan) shell commands that install the system's Vulkan loader and Mesa's
#                  software driver (lavapipe) in the container
#   EXPECT_DEVICE  (vulkan) true if lavapipe works there, so the model must run on it
#   PORT           the port the server listens on (default 18080; the container shares the
#                  host's network)
#   DOCKER         the docker command (default docker; e.g. "sudo docker" locally)
set -euo pipefail

image=${1:?usage: llamacpp-smoke.sh IMAGE cpu|vulkan ENGINE MODELS}
variant=${2:?missing VARIANT}
engine=$(realpath "${3:?missing ENGINE}")
models=$(realpath "${4:?missing MODELS}")
port=${PORT:-18080}
read -ra docker <<<"${DOCKER:-docker}"
name="llamacpp-smoke-$$"
VARIANT=$variant VULKAN_PREP=${VULKAN_PREP:-} EXPECT_DEVICE=${EXPECT_DEVICE:-false} PORT=$port

# In the container: start the server, after checking the Vulkan build without and with a
# Vulkan loader. ggml skips CPU-type Vulkan devices like lavapipe unless they're named in
# GGML_VK_VISIBLE_DEVICES, so the test names device 0.
# The values are passed explicitly, so they also arrive through "sudo docker".
# shellcheck disable=SC2016 # the script runs in the container, with its own variables
"${docker[@]}" run -d --name "$name" --network host -e "VARIANT=$VARIANT" \
    -e "VULKAN_PREP=$VULKAN_PREP" -e "EXPECT_DEVICE=$EXPECT_DEVICE" -e "PORT=$PORT" \
    -v "$engine:/engine:ro" -v "$models:/models:ro" "$image" sh -euc '
    ldd --version | head -n1
    /engine/llama-server --version
    /engine/llama-quantize --help >/tmp/quantize 2>&1 || true
    grep -q "^usage: " /tmp/quantize || { cat /tmp/quantize; exit 1; }
    if [ "$VARIANT" = vulkan ]; then
        # Without a Vulkan loader the Vulkan backend cannot load: the server must still
        # start, on the CPU, so this build works on every computer.
        /engine/llama-server --list-devices | tee /tmp/before
        if grep -q "Vulkan[0-9]" /tmp/before; then echo "a Vulkan device without a loader?"; exit 1; fi
        eval "$VULKAN_PREP"
        GGML_VK_VISIBLE_DEVICES=0 /engine/llama-server --list-devices | tee /tmp/after
        if [ "$EXPECT_DEVICE" = true ]; then
            grep -q "Vulkan0" /tmp/after
            set -- --device Vulkan0 -ngl 99
        fi
    fi
    echo "Starting the server $*"
    exec env GGML_VK_VISIBLE_DEVICES=0 /engine/llama-server \
        -m /models/tinygemma3-Q8_0.gguf --mmproj /models/mmproj-tinygemma3.gguf \
        --host 127.0.0.1 --port "$PORT" -c 1024 -t 2 "$@"
' >/dev/null
cleanup() {
    echo "--- container log"
    "${docker[@]}" logs "$name" 2>&1 | tail -n 80 || true
    "${docker[@]}" rm -f "$name" >/dev/null 2>&1 || true
}
trap cleanup EXIT

# Installing the Vulkan packages can take a few minutes.
for _ in $(seq 600); do
    if curl -sf "http://127.0.0.1:$port/health" >/dev/null; then break; fi
    if [ "$("${docker[@]}" inspect -f '{{.State.Running}}' "$name")" != true ]; then
        echo "the server stopped before it was ready" >&2
        exit 1
    fi
    sleep 1
done
curl -sf "http://127.0.0.1:$port/health" >/dev/null

props=$(curl -sf "http://127.0.0.1:$port/props")
echo "build_info: $(jq -r .build_info <<<"$props"), vision: $(jq -r .modalities.vision <<<"$props")"
[ "$(jq -r .modalities.vision <<<"$props")" = true ]

ask() { # ask PICTURE: the reply and the prompt's token count, as JSON
    jq -n --arg url "data:image/png;base64,$(base64 -w0 "$models/$1")" '{
        temperature: 0, top_k: 1, max_tokens: 4,
        messages: [{role: "user", content: [
            {type: "text", text: "What is this:\n"},
            {type: "image_url", image_url: {url: $url}}]}]}' |
        curl -sf "http://127.0.0.1:$port/v1/chat/completions" \
            -H 'Content-Type: application/json' -d @- |
        jq -c '{content: .choices[0].message.content, prompt_tokens: .usage.prompt_tokens}'
}
# What tinygemma3 answers for these two pictures (llama.cpp's test_vision_api.py checks the
# same): it's tiny and gets them wrong, but always in the same way.
for check in "11_truck.png cat" "91_cat.png frog"; do
    read -r picture word <<<"$check"
    reply=$(ask "$picture")
    echo "$picture: $reply"
    # The picture became about 256 tokens of the prompt, and the answer is the expected word.
    [ "$(jq -r .prompt_tokens <<<"$reply")" -gt 200 ]
    jq -r .content <<<"$reply" | grep -qw "$word"
done
echo "OK: $variant build on $image"
