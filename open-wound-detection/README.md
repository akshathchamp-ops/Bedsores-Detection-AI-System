# Open Wound Detection

**Only a camera.** No pressure mat, no TV setup, nothing else to plug in.

Show a wound to the camera and press **Check wound**. Derma draws an outline around it, says what kind of wound it looks like, and shows how sure it is. While you hold it up, a live check already says whether it looks like a bedsore.

It helps you look. It is not a doctor.

## Start it (Mac)

Copy this into Terminal and press Enter:

```bash
cd ~/Downloads && curl -L -o derma.zip https://github.com/akshathchamp-ops/Bedsores-Detection-AI-System/archive/refs/heads/main.zip && unzip -q -o derma.zip && cd Bedsores-Detection-AI-System-main && bash open-wound-detection/start.command
```

Terminal says **Starting Open Wound Detection** and the page opens in your browser. The first run sets everything up (a few minutes). After that it starts in seconds.

Already downloaded? Double-click `start.command` in this folder, or run `bash open-wound-detection/start.command` from the project folder.

## Use it

1. **Show the wound.** Good light, about an arm's length away, the wound filling a good part of the picture. Hold still.
2. **Press Check wound** (the big blue button). It takes a few seconds.
3. **Read the answer.** The outline on the picture, the kind of wound, how sure it is, and its size (once the wound scale is set in Settings).

The red **Nurse** button calls for help with a loud alarm. Saying "help" or waving an open hand at the camera does the same. Say "stop", wave both hands, or press Stop to end it. Press `?` for the short guide on screen.

## What it needs

- A computer with Python 3.10 or newer (the start script finds it, or tells you where to get it) and a camera: the built-in one or a USB webcam.
- Internet the first time, to download the models.
- For the outline from **Check wound**: [Ollama](https://ollama.com) with the Gemma model (`ollama pull gemma4:e4b`). Without it, the live bedsore check still works and Check wound says Ollama is not running.

## Good to know

- Pictures are checked on this computer and are not saved. Only the results go into `logs/`.
- It can be wrong. If a wound gets bigger, smells, is warm or red around it, or the person has a fever, call a nurse or a doctor.
- Options go after the command: `--camera 1` uses the second camera, `--demo` tries it without a camera, `--port 8800` uses another port.

The full bedside system (camera, TV and pressure mat) is in the [main README](../README.md).
