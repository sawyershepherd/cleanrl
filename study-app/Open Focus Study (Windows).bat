@echo off
rem Opens Focus Study in its own app window (no tabs or address bar) using Microsoft Edge.
rem Keep this file in the same folder as focus-study.html.
set "APP=%~dp0focus-study.html"
set "APP=%APP:\=/%"
start "" msedge --app="file:///%APP%" --window-size=560,820
