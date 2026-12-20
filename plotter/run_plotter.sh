#!/bin/zsh
# Anycubic Vyper Mac 写字机一键启动入口
PYTHON="/Users/link/.gemini/antigravity/brain/91ec045d-f55e-4bfd-b7b2-14b4eccbd8e8/scratch/cad-venv/bin/python"
SCRIPT="/Users/link/Downloads/打印机/plotter/vyper_plotter.py"
exec "$PYTHON" "$SCRIPT" "$@"
