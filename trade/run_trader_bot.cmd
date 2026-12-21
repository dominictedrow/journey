@echo off
cd /d C:\Users\blazi\AI_projects\trade\trader
echo ==== %date% %time% >> reports\paper\scheduler.log
C:\Users\blazi\.local\bin\uv.exe run python -m trader.cli paper-rebalance >> reports\paper\scheduler.log 2>&1
