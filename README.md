# Data collection configurations for OpenArm with dora-rs

This repository provides data collection configurations for [OpenArm](https://openarm.dev/) with [dora-rs](https://dora-rs.ai/).

## Setup (PC)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git,
then run the following from the repository root after cloning:

```bash
git submodule update --init --recursive
uv sync --locked
source .venv/bin/activate
```

Check setup
```bash
LEADER=dummy ROBOT=dummy scripts/dora-envsubst run dataflow.yaml --uv
```
then access ```http://localhost:8000``` locally

Setup Openarm V1 xml.
Clone from ```https://github.com/enactic/openarm_mujoco.git```
The folder structure will be
```
openarm-teleop/
├── dora-openarm-data-collection/
│   ├── modules/
│   │   └── leader-webxr.yaml
│   └── dataflow.yaml
└── openarm_mujoco/
    └── v1/
        └── openarm_bimanual.xml
```

## Setup (Meta quest)
In host PC, run to check local IP
```bash
hostname -I
```

In host PC, generate the TLS certificate

```bash
./nodes/dora-openarm-webxr/example/prepare_tls.sh "$(hostname).local"
```

In meta quest 3, access
```
https://{ip}:8443/
```

## Firewall error
allow access from local network
```bash
sudo ufw allow from 192.168.1.0/24 to any port 8443 proto tcp
```

if still blocked, temporarily allow UDP traffic specifically from Quest's IP
```bash
sudo ufw allow from 192.168.{Quest ip} to any proto udp
```

## Teleop Test
In host PC, run
```bash
LEADER=webxr ROBOT=mujoco scripts/dora-envsubst run dataflow.yaml --uv
```
