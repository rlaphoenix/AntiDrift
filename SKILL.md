---
name: antidrift
description: Stop an AI upscaling or restoration model from changing colors, by correcting the model's own weights instead of color-matching its output afterwards. Works on most popular model types at any scale, including 1x. Measures the shift, folds a correction into the last conv, then tunes that conv against the drift of several chained passes. Use whenever a model shifts, tints, darkens or washes out colors, or the user says "color fix", "colourfix", "color drift", "antidrift", "the model changes the colors", "do the same fix to my other model", wants an existing fix made closer to perfect, or wants to test how much a model drifts when run on its own output.
---

# AntiDrift

The result is a new checkpoint with the same layer names and size that loads wherever the original did. Only the last conv changes, so line and texture drawing stay as they were.

Everything is in `scripts/antidrift.py` (`--help` for options). `spandrel` loads the model, so most popular architectures work, from `.pth` or `.safetensors`. `.onnx` files work too (`python -m pip install onnx onnx2torch onnxruntime`) and come out as `.onnx`; prefer the `.pth` when the user has both, then export it again, because it tunes with less memory. TensorRT engines are compiled and can't be edited: correct the `.onnx` or `.pth` they came from, then rebuild the engine. If it refuses a file because it holds more than weights, tell the user and stop: never load it another way, such as with `weights_only=False`. The script finds the last conv by running the model, and stops with a message when it can't correct one (not RGB in and out, no plain conv at the end, or weights it can't write back). If `spandrel` is missing, install it with `python -m pip install spandrel`.

## Before starting

- **Find the source.** `--src` needs a video the model is meant for (the low quality source, not the target). The correction is fitted to its colors. `--matrix bt601` for SD, `bt709` for HD: a wrong one here shows up as a fake shift. Check how the user's other tools decode that source, and match them.
- `--range START END` in seconds skips credits or black at the ends. Use the same range for every command, so held-out frames stay held out.
- **Check the GPU is free** (`nvidia-smi` on NVIDIA). The script uses any GPU PyTorch supports, else the CPU, where `fold` is fine but `tune` is very slow; `--device` overrides. Run one GPU job at a time. When VRAM runs out Windows quietly spills into system memory and everything crawls.
- Never overwrite the original. Write next to it as `<name>_folded.pth`, `<name>_fixed.pth`; the script refuses existing files.

## Steps

```bash
S=~/.claude/skills/antidrift/scripts/antidrift.py
A="--src source.mkv --range 0 1320"

python $S fold model.pth model_folded.pth $A                          # under a minute
python $S eval model.pth model_folded.pth $A                          # ~40 s per model
python $S tune model_folded.pth r1.pth $A --passes 3 --steps 400      # ~13 min, background
python $S eval model.pth model_folded.pth r1.pth $A
python $S tune r1.pth r2.pth $A --passes 4 --steps 500 --lr 1e-4         # only if it still needs it
python $S compare model.pth model_folded.pth r1.pth $A --out-dir out --label s01e01_mymodel
```

### 1. Diagnose and fold

`fold` prints what the model does to flat colors and the 3x3 matrix it is in effect applying. Tell the user the cause, which is often recognisable:

- Greys unchanged but saturated colors moved, and "undoing BT.709 read as BT.601" brings the error close to the fitted one: the training targets were converted with the wrong matrix and the model learned the tint.
- Neither matrix helps but the fit does: some other color difference between the training pairs.
- It stops, saying the shift is far more than drift: the model expects specially prepared input (for example missing rows painted a marker color), or the source is the wrong kind of video. Don't work around this.
- The fit barely helps: the error isn't linear, so folding won't do much. Go on to tuning, but expect less.

Models come in two designs, and `fold` says which it found:

- **Folded exactly.** The last conv draws the whole picture. It is linear, so a correction `A·out + c` goes straight into it: `W' = A·W`, `b' = A·b + c`, adjusted for the model's own scaling and offset.
- **Fitted to its features.** The model adds its output to an enlarged copy of the input, which the last conv never touches. The change it would need to make is then fitted by least squares from that conv's inputs. Check the before and after error it prints: it should land close to the "fitted 3x3 + offset" figure.

The fit compares blurred input and output, so only color counts, not the detail the model adds. Use the fitted matrix even when the cause is a textbook mismatch: on the reference model below it beat the pure inverse, because it also removes a small level drift.

### 2. Measure by chaining passes

One pass hides small errors. `eval` runs the model, area-downscales to the input size and feeds the result back in, several times, so any error compounds. A perfect fix would show no change at any pass. Judge by:

- **16-235 flats**: the colors video actually holds. The "all" column includes channels at 0 or 255, which are rare and drift most.
- **Held-out frames**: never used for tuning. They can't reach 0, because sharpening a line slightly shifts the local average too.
- **Points**: look at greys and dark colors. Drift there is easiest to see.
- **Fine luma detail** should stay near 1.00x. If it moves, the tuning is changing the drawing.

Heavy models can run out of VRAM on whole frames. Add `--crop 360 288` to use a smaller part of each.

### 3. Tune the whole last conv

A single 3x3 can't remove what remains after the fold, because the remaining error depends on the color. Re-tuning just the 3x3 against the chained drift was tried: flats improved slightly and real frames got worse, so skip it. The full last conv can correct colors differently from one another, because its inputs depend nonlinearly on the picture.

`tune` runs K chained passes and pushes each one's blurred color back to the input, while holding the full-size fine detail to the starting checkpoint's. Always start from the folded checkpoint. Run it in the background; it prints seconds per step, time left and VRAM, and saves every 50 steps.

The printed loss jumps around because each batch is different colors and crops. Don't judge by it. At the end `tune` prints the drift on fixed batches before and after, and says so if tuning didn't help: then keep the folded model or lower `--lr`. Run `eval` for the real comparison.

Stop when another round changes the 4-pass numbers by only a few percent. Going further would mean tuning earlier layers, which risks the model's look, so ask first.

### 4. Show and report

`compare` writes labelled images: source, pass 1 and last pass per model, plus a swatch chart. Look at them before reporting. Follow the project's own rules for names and labels.

Report a small table (4-pass drift for original, folded, tuned), a few color points, what drift is left, and the file paths. Don't call it perfect unless the drift is zero. Ask before copying the result into the user's model folder if they haven't said where it goes.

## Reference: a real 4x model

Source: a 22-minute SD episode from DVD. Drift after 4 passes:

| | flats 16-235, mean / max | all flats, mean / max | held-out Y/Cb/Cr rms |
|---|---|---|---|
| original | 59.5 / 110 | 64.7 / 122 | 19.6 / 11.9 / 7.7 |
| folded | 11.8 / 31.6 | 14.2 / 37.6 | 3.3 / 2.6 / 2.8 |
| one `tune` round with this script | 6.3 / 18.9 | 7.4 / 22.9 | 2.8 / 2.1 / 2.2 |
| tuned, two rounds | 5.7 / 16.4 | 7.0 / 23.3 | 2.6 / 2.1 / 1.95 |

Cause: BT.709 read as BT.601 in the training targets (red 200,40,40 came out 185,23,43).

The two-round version used 3 passes for 400 steps, then 4 passes for 500 steps at half the learning rate. Round one had no greys in its batches, so greys drifted to 120,126,123 and the second round was mostly there to fix that. The script now includes greys from the start, and one round already holds them as well (123,126,124). Its second round has not been run on this model.
