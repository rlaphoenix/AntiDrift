# AntiDrift

AI upscaling and restoration models often learn small color differences between their low and high quality training images, and then apply them to everything they process. The result is color drift. It usually comes from the two sets being graded differently, or from a color space mix-up between them, such as BT.601 and BT.709.

AntiDrift fixes the model itself. Give it a model and a video, and it measures how the model shifts colors, then writes a corrected copy that barely changes them. The copy works anywhere the original did, runs at the same speed, and keeps the same detail. There's no color-matching to do afterwards.

[![A line sweeps across three video frames. Left of it the colors have drifted, right of it they closely match the source.](docs/before-after.webp)](docs/before-after.mp4)

Three frames from an NTSC SD video (a 720x480 DVD), each run through a model twice in a row. Left of the line is the original model, and right of it is the corrected one.

The strip above the video shows the main colors of each frame drifting away from the source, starting with the source color, then after one run of the model, then after two. Black is first and white is last. The original model's colors change in visible steps, while the corrected model's stay almost solid. A second run adds to the shift from the first, which makes it easier to see.

[Watch it full size](docs/before-after.mp4)

## When it helps

- **The output doesn't match the source.** Reds look darker, skin looks pinker, or grass looks brighter than in the video you started with.
- **You mix processed and untouched shots.** The colors jump at every cut between them.
- **You run a model more than once,** or chain several. Each run adds its own shift.
- **You trained a model on two different releases,** and it learned the difference between their colors along with the detail.

It won't help with colors that were already wrong in your source, or with shifts that change from scene to scene.

## How well it works

That depends on the model: how far its colors drift, what caused it, and how the model is built. Yours could do better or worse than the example here.

### One example

These are the results for the model in the video, and only that model. They show how far colors moved after four runs in a row, which is tougher than the two in the video. Lower is better, and 0 would mean nothing changed.

| | Average shift | Worst shift |
|---|---|---|
| Original model | 59.5 | 110.0 |
| Folded | 11.8 | 31.6 |
| Folded, then tuned once | 6.3 | 19.0 |
| Folded, then tuned twice | 5.7 | 16.4 |

Shifts are distances in RGB, where each channel runs from 0 to 255, measured on flat colors in the normal video range (16 to 235). The correction isn't perfect: very saturated colors, such as pure red, still move the most.

### Other models

In quick tests on four small models with a tint trained into them on purpose, folding alone removed between 65% and 90% of the average shift after three runs. Tuning can take off more, but it doesn't always help. AntiDrift measures the drift before and after tuning, and tells you if it didn't.

To see how your own model does, use `eval`. It measures the original and corrected versions the same way.

## How it works

Only the model's last layer changes, which is why its lines and texture stay as they were.

1. **Fold.** The model runs on frames from your video, and AntiDrift works out the one color correction that best undoes its shift. That correction is built into the last layer's weights.
2. **Tune.** What's left differs from color to color, so one correction can't remove it. The last layer is then trained to hold colors still over several runs in a row, while keeping fine detail the same.

## Supported models

AntiDrift isn't tied to one kind of model, or to upscalers. It loads models with [spandrel](https://github.com/chaiNNer-org/spandrel), which recognizes most popular upscaling and restoration models, at any scale including 1x.

The model has to take and return RGB images, and end in a normal convolution layer. If it can't be corrected, AntiDrift says so and stops. It also stops for models that expect specially prepared input, such as a deinterlacer that needs its missing rows painted in first.

It's been tested on five types of model so far, four of them small ones made for testing.

### File types

| File | Can it be corrected? |
|---|---|
| `.pth`, `.pt`, `.ckpt`, `.safetensors` | Yes |
| `.onnx` | Yes, in 16-bit or 32-bit, if it takes images of any size |
| TensorRT engines | No, because they're compiled for one GPU. Correct the `.onnx` or `.pth` the engine was made from, then build it again. |

### Is it safe to load a model I downloaded?

A `.pth`, `.pt` or `.ckpt` file can hide code that runs when it's opened. AntiDrift only ever reads the weights from these, and refuses a file that holds anything else. It also refuses to open them on PyTorch versions older than 2.10, which have a known hole in that protection.

`.safetensors` files can't hold code at all, so choose that version when there is one. `.onnx` files don't run code either, but loading them has had security holes, so AntiDrift needs version 1.22 or newer of the `onnx` package.

This lowers the risk, but nothing makes an untrusted file completely safe. Get models from people you trust.

## Requirements

- Python with [PyTorch](https://pytorch.org/get-started/locally/), version 2.10 or newer
- `ffmpeg` and `ffprobe` on your PATH
- A video of the kind the model is meant for

A GPU is recommended but not required. AntiDrift uses whichever one your copy of PyTorch supports: CUDA for NVIDIA, ROCm for AMD, or Apple's and Intel's. Without one it runs on the CPU, where folding is fine but tuning is very slow. So far it's only been tested on NVIDIA and on the CPU.

With PyTorch already installed:

```bash
python -m pip install spandrel numpy opencv-python

# Only for ONNX models
python -m pip install "onnx>=1.22" onnx2torch onnxruntime
```

## Usage

You can use AntiDrift as a Claude Code skill, or run the script yourself. The skill is recommended. Both do the same work, but models drift for different reasons, and the numbers take some reading. With the skill, Claude works out the likely cause, picks the settings for your video, checks each result, and decides whether another round of tuning is worth it.

### Skill

```bash
git clone https://github.com/rlaphoenix/AntiDrift ~/.claude/skills/antidrift
```

Then ask Claude something like "this model shifts the colors, fix it", with the paths to the model and a source video.

### Manual

```bash
# 1. Fold
python scripts/antidrift.py fold model.pth model_folded.pth --src source.mkv

# 2. Tune
python scripts/antidrift.py tune model_folded.pth model_fixed.pth --src source.mkv --passes 3

# Measure the drift of each
python scripts/antidrift.py eval model.pth model_folded.pth model_fixed.pth --src source.mkv

# Save labelled comparison images
python scripts/antidrift.py compare model.pth model_fixed.pth --src source.mkv --out-dir compare
```

- Folding is quick. Tuning takes much longer, and how long depends on the model and your hardware. It prints the time left.
- Add `--matrix bt709` if the source is HD. The default, `bt601`, is for SD.
- Add `--range START END`, in seconds, to skip credits or black. Use the same range for every command.
- If a heavy model runs out of memory, use a smaller part of each frame, such as `--crop 360 288`.
- Use `--device` to choose what it runs on, such as `--device cpu`.
- ONNX models work the same way: give `.onnx` files for both the input and the output.
- It never overwrites a model.

## License

[MIT](LICENSE)
