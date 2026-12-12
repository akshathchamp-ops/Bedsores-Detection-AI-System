# Running it on a Mac

## The short way

1. Download the project (green **Code** button on GitHub → **Download ZIP**, then unzip it), or `git clone` it.
2. Double-click **start.command**.
   - If macOS says it can't be opened: right-click it → **Open** → **Open**.
   - Allow Terminal to use the camera when asked.
3. The browser opens. Close the Terminal window to stop.

Everything below is the manual way.

## 1. Get the code

In Terminal:

```bash
cd ~
git clone https://github.com/akshathchamp-ops/Bedsores-Detection-AI-System.git
cd Bedsores-Detection-AI-System
```

If you already have a copy, update it instead: `cd Bedsores-Detection-AI-System && git pull`.

## 2. Install

Use Python 3.10 or newer (`python3 --version`). If yours is older or missing, install it from python.org or with `brew install python@3.12`.

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -e ".[yolo,dev]"
pytest -q
```

All tests should pass. Run `source venv/bin/activate` again each time you open a new Terminal window.

## 3. Optional: the wound model

For wound scanning (outline and type), install Ollama from ollama.com, open the app, then:

```bash
ollama pull gemma4:e4b
```

Everything else (posture, outline, guide, touch, timer) works without it. To skip it, add `--no-wound`.

## 4. Try it with just the webcam

In the browser (recommended):

```bash
derma-ui                # opens http://127.0.0.1:8765
derma-ui --no-wound     # if Ollama is not installed
derma-ui --camera 1     # another camera
derma-ui --demo         # simulated patient, no camera
```

Keys in the page: `S` scan wound, `T` log turn, `Space` pause, `O` outline, `K` skeleton, `Z` pressure points, `W` wound, `L` labels, `M` mirror. Stop with `Ctrl+C` in Terminal.

Or the OpenCV window:

```bash
derma --no-projector
```

- The first time, macOS asks to let Terminal use the camera. Click **Allow**. If you missed it: System Settings → Privacy & Security → Camera → turn on Terminal, then run again.
- The first run downloads the pose and hand models (about 17 MB) into `models/`.
- Lie down or sit in view. You should see your outline, skeleton, posture label, pressure points, and the position checks on the left.
- Press `q` to quit.

If the wrong camera opens (for example an iPhone through Continuity Camera), use `derma --no-projector --camera 1`.

## 5. With the projector

1. Plug in the projector. In System Settings → Displays, choose **Extend** (not Mirror).
2. Note how far right the projector screen starts. With a 1920-wide main screen it starts at 1920.
3. Run:

   ```bash
   derma --projector 1920x1080 --projector-x 1920
   ```

4. A chessboard appears on the projector and calibrates by itself. If it doesn't, dim the lights and press `c`, or press `m` and click the four projected corners.

See [HARDWARE_SETUP.md](HARDWARE_SETUP.md) for mounting, touch buttons and wound scale.

## Keys

`q` quit · `s` scan wound · `o` outline · `z` pressure zones · `g` position guide · `t` log a turn · `f` freeze · `c`/`m` calibrate

## Troubleshooting

| Problem | Fix |
|---|---|
| `command not found: derma` | run `source venv/bin/activate` first |
| "Could not open camera" | camera permission for Terminal (step 4), or try `--camera 1` |
| Projector window opens on the laptop screen | check `--projector-x` matches where the projector display starts |
| "Ollama is not running" | open the Ollama app, or use `--no-wound` |
| Posture says "unknown" | shoulders and hips must be visible to the camera; move the blanket or camera |
