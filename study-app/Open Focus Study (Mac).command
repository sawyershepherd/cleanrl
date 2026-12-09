#!/bin/bash
# Opens Focus Study in its own app window (no tabs or address bar).
# Keep this file in the same folder as focus-study.html.
DIR="$(cd "$(dirname "$0")" && pwd)"
URL="file://$DIR/focus-study.html"
if [ -d "/Applications/Google Chrome.app" ]; then
  open -na "Google Chrome" --args --app="$URL" --window-size=560,820
elif [ -d "/Applications/Microsoft Edge.app" ]; then
  open -na "Microsoft Edge" --args --app="$URL" --window-size=560,820
else
  echo "Install Google Chrome or Microsoft Edge for the app window. Opening in your default browser instead."
  open "$DIR/focus-study.html"
fi
