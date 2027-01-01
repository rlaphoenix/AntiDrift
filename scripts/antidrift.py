"""Stop an AI upscaling or restoration model from shifting colors, by changing only its last conv.

  fold    <model> <out>   measure the shift, work out the correction and build it into the last conv
  tune    <init>  <out>   tune the whole last conv against the drift of K chained passes
  eval    <model> [...]   drift over chained passes: flat colors + held-out frames (first model = detail reference)
  compare <model> [...]   labelled PNGs of the same (needs --out-dir)
All take --src VIDEO. Needs torch, spandrel (loads the models), numpy and cv2; onnx, onnx2torch and onnxruntime for .onnx models; ffmpeg/ffprobe on PATH.
Runs on whatever device PyTorch finds, or the CPU (--device to choose)."""
import argparse, math, os, pickle, subprocess, sys, time
from types import SimpleNamespace
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint
try: import spandrel
except ImportError: sys.exit('this needs spandrel: python -m pip install spandrel')

DEV = torch.accelerator.current_accelerator() if hasattr(torch, 'accelerator') and torch.accelerator.is_available() else torch.device('cuda' if torch.cuda.is_available() else 'cpu')      # AMD's ROCm build also calls itself cuda
P = 16                                                  # reflect padding around every model input
LV = [0, 16, 64, 128, 192, 235, 255]
CUBE = np.array([(r, g, b) for r in LV for g in LV for b in LV], np.float32)
LIMITED = ((CUBE >= 16) & (CUBE <= 235)).all(1)
PTS = np.array([(128,128,128), (16,16,16), (235,235,235), (60,30,20), (180,120,90), (230,190,140), (200,40,40), (40,200,40),
                (40,40,200), (250,220,60), (90,140,200), (0,192,128), (128,0,255), (255,0,0)], np.float32)


# ---- model ----------------------------------------------------------------------------------------------------------------
def read(path):
    """Weights only. Model files other than .safetensors and .onnx can hold code, so never load them any other way."""
    if path.lower().endswith('.safetensors'):
        from safetensors.torch import load_file; return load_file(path)
    if tuple(map(int, torch.__version__.split('.')[:2])) < (2, 10): sys.exit(f'{path}: PyTorch {torch.__version__} has a known hole that lets a model file run code. Update to 2.10 or newer, or use a .safetensors file')
    try: return torch.load(path, map_location='cpu', weights_only=True)
    except Exception as e:                                  # torch's own message goes on to suggest loading it unsafely
        if 'TorchScript' in str(e): sys.exit(f'{path}: this is a TorchScript program, not just weights, so it was not loaded. Use the .pth or .safetensors it was made from')
        if isinstance(e, pickle.UnpicklingError): sys.exit(f'{path}: this file holds more than weights, which could be harmful code, so it was not loaded. Use a .safetensors version if there is one')
        raise

def load_onnx(path):
    """An ONNX graph as a torch model, in 32-bit so it also runs where 16-bit doesn't; same fields as spandrel's."""
    try: import onnx, onnx2torch, onnxruntime
    except ImportError: sys.exit('ONNX models need three more packages: python -m pip install onnx onnx2torch onnxruntime')
    if tuple(map(int, onnx.__version__.split('.')[:2])) < (1, 22): sys.exit(f'onnx {onnx.__version__} has known holes that a model file could use. Update it: python -m pip install -U onnx')
    from onnx2torch.node_converters.registry import add_converter, get_converter
    for v in (18, 19):                                      # newer exporters write these; same as 13 unless antialiased, which the check below would catch
        try: add_converter('Resize', v)(get_converter('Resize', 13))
        except ValueError: pass
    from onnx import numpy_helper as nh, TensorProto as T
    g = onnx.load(path); half = lambda t: t.CopyFrom(nh.from_array(nh.to_array(t).astype(np.float32), t.name)) if t.data_type == T.FLOAT16 else None
    for t in g.graph.initializer: half(t)
    for v in [*g.graph.input, *g.graph.output, *g.graph.value_info]:
        if v.type.tensor_type.elem_type == T.FLOAT16: v.type.tensor_type.elem_type = T.FLOAT
    for n in g.graph.node:
        for a in n.attribute:
            if a.HasField('t'): half(a.t)
            if n.op_type == 'Cast' and a.name == 'to' and a.i == T.FLOAT16: a.i = T.FLOAT
    try:
        net = onnx2torch.convert(g).eval()
        run = onnxruntime.InferenceSession(path, providers=['CPUExecutionProvider']); i = run.get_inputs()[0]; x = torch.rand(1, 3, 64, 64)
        with torch.inference_mode(): y = net(x)
        assert torch.is_tensor(y) and y.ndim == 4 and y.shape[1] == 3 and y.shape[-1] == y.shape[-2] and y.shape[-1] % 64 == 0
        want = run.run(None, {i.name: x.numpy().astype(np.float16 if '16' in i.type else np.float32)})[0]; off = np.abs(y.numpy() - want).max()
        assert off < .02, f'converted model is off by {off:.3f}'
    except Exception as e: sys.exit(f'{path}: cannot use this ONNX model, it has to take RGB of any size and return RGB ({type(e).__name__}: {str(e)[:200]})')
    return SimpleNamespace(architecture=SimpleNamespace(name='ONNX'), scale=y.shape[-1]//64, supports_half=False, model=net, size_requirements=SimpleNamespace(multiple_of=16, minimum=64, square=False))

def save_onnx(src, new, m, out):
    import onnx; from onnx import numpy_helper as nh
    g = onnx.load(src); init = {t.name: t for t in g.graph.initializer}; uses = [i for n in g.graph.node for i in n.input]
    same = lambda name, a: name in init and tuple(init[name].dims) == tuple(a.shape) and np.array_equal(nh.to_array(init[name]).astype(np.float32), a.float().numpy())
    hit = [n for n in g.graph.node if n.op_type == 'Conv' and len(n.input) == 1 + len(new) and all(same(i, a) for i, (a, _) in zip(n.input[1:], new))]
    if len(hit) != 1: sys.exit(f'{src}: stores its last conv ({m.name}) in a form this cannot write back')
    for i, (_, b) in enumerate(new, 1):
        name = hit[0].input[i]; t = nh.from_array(b.numpy().astype(nh.to_array(init[name]).dtype), name)
        if uses.count(name) == 1: init[name].CopyFrom(t)
        else: t.name = hit[0].input[i] = name + '_last'; g.graph.initializer.append(t)          # exporters share equal tensors between layers
    onnx.checker.check_model(g); onnx.save(g, out)

class Model:
    """Any RGB model spandrel can load, or an ONNX file, plus its last conv, found by running it."""
    def __init__(s, path):
        s.path = path
        if path.lower().endswith(('.engine', '.trt', '.plan')): sys.exit(f'{path}: a TensorRT engine is compiled and cannot be edited. Correct the model it was built from, then build it again')
        if path.lower().endswith('.onnx'): d = load_onnx(path)
        else:
            try: d = spandrel.ModelLoader(device='cpu').load_from_state_dict(spandrel.canonicalize_state_dict(read(path)))
            except Exception as e: sys.exit(f'{path}: cannot load this model ({type(e).__name__}: {str(e)[:200]})')
            if not isinstance(d, spandrel.ImageModelDescriptor) or (d.input_channels, d.output_channels) != (3, 3):
                sys.exit(f'{path}: {d.architecture.name} is not a plain RGB in, RGB out model')
        s.arch, s.scale, s.half, s.size = d.architecture.name, d.scale, d.supports_half and DEV.type != 'cpu', d.size_requirements
        s.net = d.model.requires_grad_(False).eval().to(DEV); order = []
        hooks = [m.register_forward_hook(lambda m, i, o, n=n: order.append((n, m, i[0].shape[1]))) for n, m in s.net.named_modules() if isinstance(m, nn.Conv2d)]
        x = torch.rand(1, 3, 64, 64, device=DEV)
        with torch.inference_mode(): y = up(s, x)
        for h in hooks: h.remove()
        s.name, s.last, _ = order[-1]; s.n = math.isqrt(s.last.out_channels//3)      # n: pixel shuffle after the last conv
        if s.last.out_channels != 3*s.n**2 or s.last.groups != 1: sys.exit(f'{path}: {s.arch} does not end in a conv this can correct ({s.last})')
        # out = gain * shuffle(conv) + base. A flat base is a plain offset; otherwise the model adds to an enlarged copy of its input.
        zero = s.weights(torch.zeros_like(s.last.weight), None if s.last.bias is None else torch.zeros_like(s.last.bias))
        with torch.inference_mode():
            base = up(s, x, zero)
            if (y - base).abs().max() < 1e-4: sys.exit(f'{path}: {s.arch}: the last conv found ({s.name}) does not drive the output')
            s.direct = s.last.bias is not None and base.std((-1, -2)).max().item() < 1e-4; s.base = base.mean((0, -1, -2)).double().cpu()
            s.gain = None if s.last.bias is None else (up(s, x, {**zero, s.name + '.bias': torch.ones_like(s.last.bias)}) - base).mean().item()
    def weights(s, w=None, b=None):
        """Parameters for functional_call; by default a frozen copy of the current ones."""
        w = s.last.weight.detach().clone() if w is None else w; b = s.last.bias.detach().clone() if b is None and s.last.bias is not None else b
        return {s.name + '.weight': w} | ({} if b is None else {s.name + '.bias': b})
    def set(s, weight, bias):
        s.last.weight.data = weight.to(s.last.weight)
        if bias is not None: s.last.bias.data = bias.to(s.last.bias)

def save_vram(net):
    """Recompute the model's repeated blocks in the backward pass instead of keeping them, so K chained passes fit."""
    kinds, total = {}, sum(p.numel() for p in net.parameters())
    for b in net.modules():
        if next(b.children(), None) is not None: kinds.setdefault(type(b), []).append(b)
    kinds = [v for v in kinds.values() if len(v) >= 8 and sum(p.numel() for b in v for p in b.parameters()) > total/2]
    for b in min(kinds, key=len, default=[]):
        def run(*a, f=b.forward, **k): return checkpoint(f, *a, use_reentrant=False, **k) if any(torch.is_tensor(t) and t.requires_grad for t in a) else f(*a, **k)
        b.forward = run

def save(src, old, m, out):
    """The source file with only the last conv replaced: same structure, names and dtypes."""
    new = [(v.cpu(), (m.last.weight if k.endswith('.weight') else m.last.bias).detach().cpu()) for k, v in old.items()]; hit = set()
    if src.lower().endswith('.onnx'): return save_onnx(src, new, m, out)
    raw = read(src)
    def walk(d):
        for k, v in d.items():
            if isinstance(v, dict): d[k] = walk(type(v)(v))
            elif torch.is_tensor(v):
                for i, (a, b) in enumerate(new):
                    if v.shape == a.shape and torch.equal(v.float(), a.float()): d[k] = b.to(v.dtype).contiguous(); hit.add(i)
        return d
    raw = walk(raw)
    if len(hit) != len(new): sys.exit(f'{src}: {m.arch} stores its last conv ({m.name}) in a form this cannot write back')
    if out.lower().endswith('.safetensors'):
        from safetensors.torch import save_file; save_file(raw, out)
    else: torch.save(raw, out)


# ---- source frames --------------------------------------------------------------------------------------------------------
def frames(a, which):
    """44 training frames spread evenly over the range; 11 held-out ones halfway between training frames, never trained on."""
    lo, hi = a.range or (0, float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', a.src])))
    step = (hi - lo)/44
    ts = [lo + step*(i + .5) for i in range(44)] if which == 'train' else [lo + step*(3 + 4*i) for i in range(11)]
    if which == 'fit': ts = [lo + step*(1 + 4*i) for i in range(11)]
    vf = f'scale=in_range=tv:in_color_matrix={a.matrix},format=rgb24'
    out = []
    for t in ts:
        png = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t:.3f}', '-i', a.src, '-frames:v', '1', '-vf', vf, '-c:v', 'png', '-f', 'image2pipe', '-'], capture_output=True)
        if not png.stdout: sys.exit(f'no frame at {t:.1f}s: {png.stderr.decode()[-300:]}')
        im = cv2.cvtColor(cv2.imdecode(np.frombuffer(png.stdout, np.uint8), 1), cv2.COLOR_BGR2RGB)
        (h, w), (cw, ch) = im.shape[:2], a.crop; y, x = max(0, (h - ch)//2), max(0, (w - cw)//2)
        out.append(im[y:y+ch, x:x+cw])                  # ponytail: centre crop for bigger sources, tile if edges ever matter
    return np.stack(out), ts

def tens(fr): return torch.from_numpy(fr).to(DEV).permute(0, 3, 1, 2).float()/255


# ---- measuring ------------------------------------------------------------------------------------------------------------
def rgb2yuv(kr, kb):
    kg = 1 - kr - kb
    return np.array([[kr, kg, kb], [-kr/(2*(1-kb)), -kg/(2*(1-kb)), .5], [.5, -kg/(2*(1-kr)), -kb/(2*(1-kr))]])
E601, E709 = rgb2yuv(.299, .114), rgb2yuv(.2126, .0722)

def lowpass(x, s=6.):
    """Color without detail."""
    r = int(3*s); k = torch.exp(-torch.arange(-r, r+1, device=x.device).float()**2/(2*s*s)); k = k/k.sum(); C = x.shape[1]
    x = F.pad(x, (r, r, r, r), mode='reflect')
    return F.conv2d(F.conv2d(x, k.view(1,1,1,-1).expand(C,1,1,-1), groups=C), k.view(1,1,-1,1).expand(C,1,-1,1), groups=C)

def up(m, x, weights=None, crop=True):
    """Full-size output, not clamped; `weights` runs the model with another last conv."""
    s = m.scale; H, W = x.shape[-2:]; q, lo = m.size.multiple_of, m.size.minimum
    h, w = (max(lo, math.ceil((v + 2*P)/q)*q) for v in (H, W))
    if m.size.square: h = w = max(h, w)
    x = F.pad(x, (P, w - W - P, P, h - H - P), mode='reflect' if max(w - W - P, h - H - P) < min(H, W) else 'replicate')
    with torch.autocast(DEV.type, torch.float16, enabled=m.half):
        if weights is not None: y = functional_call(m.net, weights, (x,))
        else: y = m.net(x)
    return (y[..., s*P:s*(P + H), s*P:s*(P + W)] if crop else y).float()

def down(m, y): return F.avg_pool2d(y, m.scale) if m.scale > 1 else y
def one_pass(m, x): return down(m, up(m, x).clamp(0, 1))

@torch.inference_mode()
def drift_flats(m, K, cols):
    """Centre mean of flat patches after each pass, 8-bit RGB: K+1, N, 3."""
    x = torch.from_numpy(cols/255).float().to(DEV).view(-1, 3, 1, 1).expand(-1, 3, 48, 48); res = [cols]
    for _ in range(K):
        x = torch.cat([one_pass(m, b) for b in x.split(16)]); res.append((x[..., 16:32, 16:32].mean((-1, -2))*255).cpu().numpy())
    return np.stack(res)

def ycc(d): return torch.einsum('ij,bjhw->bihw', torch.tensor(E601, dtype=torch.float32, device=DEV), d)*255

@torch.inference_mode()
def drift_frames(m, X, K):
    """Blurred Y/Cb/Cr rms error against the input after each pass: K, 3."""
    x, L0, out = X, lowpass(X), []
    for _ in range(K):
        x = torch.cat([one_pass(m, b) for b in x.split(1)]); out.append(ycc(lowpass(x) - L0).pow(2).mean((0, 2, 3)).sqrt().cpu().numpy())
    return np.array(out)

@torch.inference_mode()
def luma_detail(m, X):
    """Strength of fine luma detail in the full-size output of pass 1."""
    y = ycc(up(m, X[len(X)//2:][:1]))[:, :1]; return (y - lowpass(y, 2)).std().item()


# ---- commands -------------------------------------------------------------------------------------------------------------
@torch.inference_mode()
def fold(a):
    m = Model(a.models[0]); old = m.weights(); print(f'{m.arch}, {m.scale}x, last conv {m.name}')
    for c, o in zip(PTS.astype(int), drift_flats(m, 1, PTS)[1]): print(f'  {tuple(c.tolist())} -> {tuple(o.round().astype(int).tolist())}')
    X = tens(frames(a, 'fit')[0])
    Y = torch.cat([down(m, up(m, b)) for b in X.split(1)])          # not clamped: the fold acts before the clamp
    I, O = (lowpass(t).permute(0, 2, 3, 1).reshape(-1, 3).double().cpu().numpy() for t in (X, Y))
    one = np.ones((len(I), 1)); rms = lambda e: np.sqrt((e**2).mean())*255
    fwd = np.linalg.lstsq(np.c_[I, one], O, rcond=None)[0]; C = np.linalg.lstsq(np.c_[O, one], I, rcond=None)[0]; A, c = C[:3].T, C[3]
    print('model shift, out = M in + o: M\n', fwd[:3].T.round(4), 'o', fwd[3].round(4))
    print(f'blurred RGB rms error: none corrected {rms(O - I):.2f}, fitted 3x3 + offset {rms(O @ A.T + c - I):.2f}', end='')
    for n, T in (('BT.709 read as BT.601', np.linalg.inv(E601) @ E709), ('BT.601 read as BT.709', np.linalg.inv(E709) @ E601)):
        print(f', undoing "{n}" {rms(O @ np.linalg.inv(T).T - I):.2f}', end='')
    print('\ncorrection A\n', A.round(6), 'c', c.round(6)); A, c = torch.tensor(A), torch.tensor(c)
    if rms(O - I) > 30: sys.exit('this is far more than color drift, so nothing was written: the model probably expects specially prepared input, or --src is not the kind of video it is for')
    (fold_exact if m.direct else fold_fit)(m, A, c, X)
    Z = torch.cat([down(m, up(m, b)) for b in X.split(1)]); L = lowpass(X)
    print(f'{"folded exactly" if m.direct else "the model adds to its enlarged input, so the correction was fitted to its features"}: '
          f'blurred RGB rms error {(lowpass(Y) - L).pow(2).mean().sqrt()*255:.2f} -> {(lowpass(Z) - L).pow(2).mean().sqrt()*255:.2f}')
    save(m.path, old, m, a.models[1]); print(a.models[1])

def fold_exact(m, A, c, X):
    """out = gain*conv + base and the conv is linear, so A out + c goes straight into its weights."""
    w, b = (t.detach().double().cpu().unflatten(0, (3, m.n**2)) for t in (m.last.weight, m.last.bias)); x = X[:1, :, :96, :96]; want = torch.einsum('ij,bjhw->bihw', A.float().to(DEV), up(m, x)) + c.float().to(DEV).view(1, 3, 1, 1)
    m.set(torch.einsum('ij,jkchw->ikchw', A, w).flatten(0, 1), (A @ b + ((A @ m.base + c - m.base)/m.gain)[:, None]).flatten())
    e = (up(m, x) - want).abs().max().item()
    if e > .02: sys.exit(f'{m.arch}: folding did not give the expected colors (off by {e*255:.1f}/255)')

def fold_fit(m, A, c, X):
    """The correction also has to cover the enlarged input, which the last conv never touches: least squares from its 3x3 inputs to the change needed."""
    k, pad, bias = m.last.kernel_size, m.last.padding, m.last.bias is not None; h = []; hook = m.last.register_forward_pre_hook(lambda _, i: h.append(i[0]))
    flats = torch.from_numpy(CUBE[::3]/255).float().to(DEV).view(-1, 3, 1, 1).expand(-1, 3, 48, 48); D = m.last.in_channels*k[0]*k[1] + bias; G, R = (torch.zeros(D, n, dtype=torch.float64) for n in (D, m.last.out_channels))
    g = m.gain or 1.
    for group in (X.split(1), flats.split(16)):
        for x in group:
            h.clear(); y = up(m, x, crop=False); d = (torch.einsum('ij,bjhw->bihw', A.float().to(DEV) - torch.eye(3, device=DEV), y) + c.float().to(DEV).view(1, 3, 1, 1))/g
            T = F.pixel_unshuffle(d, m.n).flatten(2); U = F.unfold(h[0].float(), k, padding=pad)
            if U.shape[-1] != T.shape[-1]: sys.exit(f'{m.arch}: layout after the last conv not understood')
            U, T = (t.transpose(1, 2).flatten(0, 1) for t in (U, T)); s = torch.randperm(len(U), device=DEV)[:20000]; U, T = U[s].cpu().double(), T[s].cpu().double()          # 64-bit does not exist on every GPU
            if bias: U = torch.cat([U, torch.ones_like(U[:, :1])], 1)
            G += U.T @ U/len(U); R += U.T @ T/len(U)
    hook.remove(); B = torch.linalg.solve(G + 1e-4*G.diagonal().mean()*torch.eye(D), R).T.to(m.last.weight)
    n = D - bias; m.set(m.last.weight + B[:, :n].reshape(m.last.weight.shape), m.last.bias + B[:, n] if bias else None)

def tune(a):
    init, out = a.models; m = Model(init); start = m.weights(); last = m.last.requires_grad_(True); save_vram(m.net); seen = []; last.register_forward_pre_hook(lambda _, i: seen.__setitem__(slice(None), [i[0].detach()]) if not i[0].requires_grad else None)
    X = torch.from_numpy(frames(a, 'train')[0]).permute(0, 3, 1, 2); torch.manual_seed(0); rng = np.random.default_rng(1); S = 96
    def batch():
        """6 picture crops and 16 flat colors (greys included, or greys and shadows drift); flats can be small, they hold no detail."""
        h, w = X.shape[-2:]; crops = [X[i, :, y:y+S, x:x+S] for i, y, x in zip(rng.integers(0, len(X), 6), rng.integers(0, h-S, 6), rng.integers(0, w-S, 6))]
        g = rng.uniform(0, 255, 4); cols = np.r_[CUBE[rng.integers(0, len(CUBE), 8)], rng.uniform(0, 255, (4, 3)), np.c_[g, g, g]].astype(np.float32)
        return [t.to(DEV)/255 for t in (torch.stack(crops).float(), torch.from_numpy(cols).view(-1, 3, 1, 1).expand(-1, 3, 48, 48))]
    hp = lambda y: y - lowpass(y, 2); e = P*m.scale; fixed = batch() + batch()
    with torch.no_grad(): up(m, fixed[0]); scale = .15/seen[-1].float().pow(2).mean().sqrt().item()      # same size of step in the picture for every model
    gain = m.gain or 1.; groups = [dict(params=[last.weight], lr=a.lr*scale/gain)] + ([dict(params=[last.bias], lr=a.lr/gain)] if last.bias is not None else [])
    opt = torch.optim.Adam(groups); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    @torch.no_grad()
    def drift():
        """Color error over the passes on batches that stay the same, to tell if tuning helped."""
        t = 0
        for x0 in fixed:
            x = x0
            for _ in range(a.passes): x = one_pass(m, x); t += (lowpass(x, 4) - lowpass(x0, 4))[..., P:-P, P:-P].pow(2).mean().item()*len(x0)
        return 255*(t/a.passes/sum(map(len, fixed)))**.5
    before = drift()
    gpu = DEV.type == 'cuda'; free = torch.cuda.mem_get_info()[0]/2**30 if gpu else 0; t = time.time()
    for it in range(a.steps):
        opt.zero_grad(); C = D = 0
        for x0 in batch():
            L0 = lowpass(x0, 4); x = x0; color = detail = 0
            for k in range(a.passes):
                if k == 0:                                  # full-size detail has to stay what the start checkpoint draws
                    y = up(m, x); change = [v - start[m.name + k] for k, v in (('.weight', last.weight), ('.bias', last.bias)) if v is not None]
                    d = F.pixel_shuffle(F.conv2d(seen[-1].float(), *change, padding=last.padding), m.n)*(m.gain or 1.)     # what the change adds to the picture
                    detail = hp(d)[..., 2*e:-2*e, 2*e:-2*e].pow(2).mean()
                else: y = up(m, x)
                x = down(m, y.clamp(0, 1)); color = color + (lowpass(x, 4) - L0)[..., P:-P, P:-P].pow(2).mean()/a.passes
            n = len(x0)/22; ((color + detail)*n*1e4).backward(); C += color.item()*n*255**2; D += detail.item()*n*255**2
        opt.step(); sched.step()
        if it in (0, 5) or it % 50 == 0 or it == a.steps-1:
            s = (time.time() - t)/(it + 1)
            print(f'{it} color {C:.3f} detail {D:.3f} | {s:.1f} s/step, {s*(a.steps-it-1)/60:.0f} min left' + (f' | '
                  f'VRAM peak {torch.cuda.max_memory_reserved()/2**30:.1f} GB, {free:.1f} was free' if gpu else ''), flush=True)
            save(init, start, m, out)
    after = drift(); print(f'drift on fixed test batches: {before:.2f} -> {after:.2f}' + ('' if after < before else '  TUNING DID NOT HELP: keep the start model, or try a lower --lr')); print(out)

def evaluate(a):
    X = tens(frames(a, 'held')[0]); d0 = None
    for p in a.models:
        m = Model(p); fl = drift_flats(m, a.passes, CUBE); E = np.linalg.norm(fl[1:] - fl[0], axis=-1); fd = drift_frames(m, X, a.passes)
        d = luma_detail(m, X); d0 = d0 or d
        print(f'== {os.path.basename(p)}  | fine luma detail {d/d0:.3f}x the first model')
        for k in range(a.passes):
            print(f' pass {k+1}: flats |dRGB| mean/max  all {E[k].mean():5.2f}/{E[k].max():6.2f}  16-235 {E[k][LIMITED].mean():5.2f}/{E[k][LIMITED].max():6.2f}'
                  f' | held-out frames Y/Cb/Cr rms ' + '/'.join(f'{v:.2f}' for v in fd[k]))
        pf = drift_flats(m, a.passes, PTS).round().astype(int)
        print('  points, in -> pass 1 / last: ' + '  '.join(f'{tuple(q[0].tolist())}->{tuple(q[1].tolist())}/{tuple(q[-1].tolist())}' for q in pf.transpose(1, 0, 2)), flush=True)
        del m

def text(img, s, x, y, c=(255, 255, 255)): cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .38, c, 1, cv2.LINE_AA)

@torch.inference_mode()
def compare(a):
    fr, ts = frames(a, 'held'); src = os.path.basename(a.src); stamp = time.strftime('%Y%m%d-%H%M'); K = a.passes; os.makedirs(a.out_dir, exist_ok=True)
    ms = [(os.path.basename(p), Model(p)) for p in a.models]
    def write(name, img):
        p = os.path.join(a.out_dir, f'{a.label}_{name}_{stamp}.png')
        if os.path.exists(p): sys.exit(f'{p} exists')
        cv2.imwrite(p, img[..., ::-1]); print(p)
    def pane(x, lines):
        im = (x[0].permute(1, 2, 0).cpu().numpy()*255).round().clip(0, 255).astype(np.uint8).copy(); h = 14*len(lines) + 6
        im[:h] = (im[:h]*.3).astype(np.uint8)
        for i, s in enumerate(lines): text(im, s, 5, 14*(i+1))
        return im
    for j in (len(ts)//2, len(ts)-2):
        x0 = tens(fr[j:j+1]); head = f'{src} t={ts[j]:.1f}s, {a.matrix} -> RGB'; rows = []
        for n, m in ms:
            x, row = x0, [pane(x0, [head, 'SOURCE (pass 0)'])]
            for k in range(1, K+1):
                x = one_pass(m, x); r = ycc(lowpass(x) - lowpass(x0)).pow(2).mean((0, 2, 3)).sqrt().tolist()
                if k in (1, K): row.append(pane(x, [head, n, f'chained pass {k}: x{m.scale} then area /{m.scale} each pass', 'blurred Y/Cb/Cr rms vs source %.2f/%.2f/%.2f' % tuple(r)]))
            rows.append(np.hstack(row))
        write(f'passes-t{ts[j]:.0f}', np.vstack(rows))
    W, G, L = 44, (K+1)*44 + 130, 130; img = np.full((40 + len(PTS)*50, L + len(ms)*G, 3), 24, np.uint8)
    text(img, f'flat colors, chained x{ms[0][1].scale} + area downscale | each group: input, pass 1-{K}, then |dRGB| after pass {K} | {stamp}', 6, 14)
    for j, (n, m) in enumerate(ms):
        r = drift_flats(m, K, PTS); text(img, n[-44:], L + j*G, 32)
        for i, p in enumerate(PTS):
            y = 40 + i*50; text(img, str(tuple(p.astype(int).tolist())), 4, y + 26)
            for k in range(K+1): img[y:y+W, L + j*G + k*W:L + j*G + (k+1)*W] = r[k][i].round().clip(0, 255)
            text(img, f'{np.linalg.norm(r[K][i] - r[0][i]):.1f}', L + j*G + (K+1)*W + 6, y + 26)
    write('points', img)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['fold', 'tune', 'eval', 'compare']); ap.add_argument('models', nargs='+')
    ap.add_argument('--src', required=True, help='video the model is meant for')
    ap.add_argument('--matrix', default='bt601', help="the video's YCbCr matrix: bt601 for SD, bt709 for HD")
    ap.add_argument('--range', nargs=2, type=float, metavar=('START', 'END'), help='seconds to sample from (default: whole file)')
    ap.add_argument('--crop', nargs=2, type=int, default=(720, 576), metavar=('W', 'H'), help='centre of the frame to use; smaller if a heavy model runs out of VRAM')
    ap.add_argument('--passes', type=int, default=4); ap.add_argument('--steps', type=int, default=400); ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--out-dir'); ap.add_argument('--label', default='antidrift', help='start of compare file names')
    ap.add_argument('--device', type=torch.device, default=DEV, help='what to run on, such as cuda, cuda:1, mps or cpu (default: %(default)s)')
    a = ap.parse_args(); DEV = a.device
    if a.cmd in ('fold', 'tune'):
        if len(a.models) != 2: ap.error(f'{a.cmd} takes an input and an output checkpoint')
        kind = lambda f: f.lower().endswith('.onnx')
        if kind(a.models[0]) != kind(a.models[1]): ap.error('an ONNX model is saved as .onnx, and any other kind is not')
        if os.path.exists(a.models[1]): ap.error(f'{a.models[1]} exists, not overwriting')
    if a.cmd == 'compare' and not a.out_dir: ap.error('compare needs --out-dir')
    {'fold': fold, 'tune': tune, 'eval': evaluate, 'compare': compare}[a.cmd](a)
