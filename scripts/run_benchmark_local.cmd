@echo off
title Image registration benchmark (do not close)
cd /d D:\Optimization\Image-Registration
"C:\Program Files\Git\bin\bash.exe" scripts/run_benchmark_local.sh >> results\run_benchmark_local.log 2>&1
