# Justfile — mixup: boot the cluster swarm and the web UI.
#
# The "swarm" is the set of mixup node containers (2 GPU + 3 CPU) run locally via
# Docker; the web UI is the SvelteKit app in apps/mixup-web. Both read the same lab
# config, so they must agree on `config` (node names -> host ports).
#
# The model is baked into the Docker image via packages/mixup-core/.../constants.py
# (MODEL_NAME / HF_MODEL_ID). To switch models: edit constants.py, then `just build`.

# The lab config to boot (node roster, expert partition, budgets).
config := "bench_config_1b.json"

# ---------- swarm ----------

# Boot the cluster swarm (default target).
up:
    nix develop --command mixup-lab up {{config}}

# Tear down the cluster swarm.
down:
    nix develop --command mixup-lab down {{config}}

# Per-node cluster status.
status:
    nix develop --command mixup-lab status {{config}}

# Validate the config and print the run plan (Docker-free).
doctor:
    nix develop --command mixup-lab doctor {{config}}

# Print the equivalent `docker run` commands (Docker-free).
render:
    nix develop --command mixup-lab render {{config}}

# ---------- web UI ----------

# Boot the web UI (dev server; points at {{config}}). Foreground; Ctrl-C to stop.
webui:
    cd apps/mixup-web && MIXUP_CONFIG=../../{{config}} npm run dev

# Boot the swarm, then the web UI (foreground).
dev: up webui

# ---------- image ----------

# Rebuild the multi-arch image (after changing constants.py model) and pull it locally.
build:
    docker buildx build --platform linux/amd64,linux/arm64 --push -t ghcr.io/lalitm1004/mixup:latest .
    docker pull ghcr.io/lalitm1004/mixup:latest

# ---------- benchmark ----------

# Fault-injection benchmark (skip generation scenarios).
bench-failover:
    nix develop --command mixup-lab bench {{config}} --failover-only --failover-runs 15
