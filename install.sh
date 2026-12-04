#!/bin/bash
# sets up the venv and the manager's unit; run detached, log in install.log
set -e
cd /opt/llm-manager
python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt
.venv/bin/python -c "import fastapi, uvicorn, httpx; print('deps ok', fastapi.__version__)"
[ -d .git ] || { git init -q; git add -A; git -c user.name=llm-manager -c user.email=llm-manager@localhost commit -qm "LLM manager: page + API to run local LLMs"; }
cp llm-manager.service /etc/systemd/system/llm-manager.service
systemctl daemon-reload
systemctl enable --now llm-manager.service
sleep 4
systemctl is-active llm-manager.service
echo INSTALL_DONE
