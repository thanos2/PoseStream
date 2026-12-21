@echo off
rem PoseStream server on ComfyUI's Python. Extra arguments are passed on, e.g. run.bat --port 8792
rem Old fp16 model: remove the --model part below
"F:\AI\ComfyUI\venv\Scripts\python.exe" "%~dp0posestream_server.py" --model causal_forcing-framewise_int8_convrot.safetensors %*
pause
