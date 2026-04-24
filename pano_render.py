#!/usr/bin/env python3
"""Headless curved-panoramic DRR from a dental CBCT DICOM.
Usage: pano_render.py <file.dcm> [out.png]"""
import sys, os, time
import numpy as np
import pydicom
from scipy import ndimage
from PIL import Image, ImageOps, ImageFilter

def find_crown_slice(hu, z_range, enamel_th=2000):
    """Pick the axial slice with many small tooth-sized blobs and few large ones."""
    best = (-1, None)
    for z in z_range:
        mask = hu[z] > enamel_th
        if mask.sum() < 100: continue
        labels, n = ndimage.label(mask)
        if n == 0: continue
        sizes = ndimage.sum(mask, labels, index=np.arange(1, n+1))
        teeth = int(((sizes >= 40) & (sizes <= 4000)).sum())
        bone  = int((sizes > 4000).sum())
        score = teeth - bone*5
        if score > best[0]:
            best = (score, z)
    return best[1]

def tooth_centroids(hu, z, hu_th=2000, z_avg=2, min_size=30, max_size=5000):
    """Return (N,2) array of (x,y) centroids for tooth-sized CCs around z."""
    D, H, W = hu.shape
    zlo, zhi = max(0, z-z_avg), min(D-1, z+z_avg)
    mask = (hu[zlo:zhi+1] > hu_th).any(axis=0)
    mask = ndimage.binary_erosion(mask, iterations=1)
    labels, n = ndimage.label(mask)
    if n == 0: return np.zeros((0,2))
    sizes = ndimage.sum(mask, labels, index=np.arange(1, n+1))
    keep = np.where((sizes >= min_size) & (sizes <= max_size))[0] + 1
    if len(keep) == 0: return np.zeros((0,2))
    cy_cx = np.array(ndimage.center_of_mass(mask, labels, keep))  # (K,2) as (y,x)
    return np.stack([cy_cx[:,1], cy_cx[:,0]], axis=1)             # (K,2) as (x,y)

def fit_parabolic_arch(points, n_samples=800):
    """PCA-rotate points, fit parabola y=ax^2+bx+c along major axis, sample along it."""
    mu = points.mean(axis=0)
    C = points - mu
    cov = C.T @ C / max(1, len(points)-1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    R = evecs[:, order]                   # columns = principal axes
    rot = C @ R
    coef = np.polyfit(rot[:,0], rot[:,1], 2)
    x0, x1 = rot[:,0].min(), rot[:,0].max()
    margin = (x1 - x0) * 0.05
    xs = np.linspace(x0 - margin, x1 + margin, n_samples)
    ys = np.polyval(coef, xs)
    pts_rot = np.stack([xs, ys], axis=1)
    return pts_rot @ R.T + mu             # back to original frame

def arc_length_resample(curve, step_vox=0.5):
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]
    n = max(400, int(total / step_vox))
    targets = np.linspace(0, total, n)
    out = np.empty((n, 2))
    j = 0
    for i, t in enumerate(targets):
        while j < len(cum)-2 and cum[j+1] < t: j += 1
        L = cum[j+1] - cum[j] or 1
        f = (t - cum[j]) / L
        out[i] = curve[j] + (curve[j+1] - curve[j]) * f
    return out, total

def compute_normals(curve):
    N = len(curve)
    nx = np.empty(N); ny = np.empty(N)
    for i in range(N):
        a = curve[max(0, i-3)]; b = curve[min(N-1, i+3)]
        dx, dy = b[0]-a[0], b[1]-a[1]
        L = np.hypot(dx, dy) or 1
        nx[i], ny[i] = -dy/L, dx/L
    return nx, ny

def render_pano(hu, curve, nx, ny, spacing_x, spacing_z, slab_mm=15.0):
    D, H, W = hu.shape
    # Z crop: require a meaningful fraction of jaw/skull tissue
    tissue_cnt = (hu > -200).reshape(D,-1).sum(axis=1)
    thr = W*H*0.05
    inds = np.where(tissue_cnt > thr)[0]
    z_top = max(0, inds[0]-2); z_bot = min(D-1, inds[-1]+2)

    slab_half_vox = slab_mm / spacing_x / 2
    t_samples = np.arange(-slab_half_vox, slab_half_vox + 1, 1.0).astype(np.float32)

    Nc = len(curve)
    xs_grid = curve[:,0:1] + nx[:,None]*t_samples[None,:]
    ys_grid = curve[:,1:2] + ny[:,None]*t_samples[None,:]
    x0 = np.floor(xs_grid).astype(int); y0 = np.floor(ys_grid).astype(int)
    fx = (xs_grid - x0).astype(np.float32); fy = (ys_grid - y0).astype(np.float32)
    valid = (x0 >= 0) & (x0 < W-1) & (y0 >= 0) & (y0 < H-1)
    x0c = np.clip(x0, 0, W-2); y0c = np.clip(y0, 0, H-2)
    w00 = (1-fx)*(1-fy); w10 = fx*(1-fy); w01 = (1-fx)*fy; w11 = fx*fy

    dZ = z_bot - z_top + 1
    pano = np.zeros((dZ, Nc), dtype=np.float32)
    hu_crop = hu[z_top:z_bot+1][::-1]      # flip so superior is row 0

    for zi in range(dZ):
        sl = hu_crop[zi]
        s00 = sl[y0c,   x0c  ]
        s10 = sl[y0c,   x0c+1]
        s01 = sl[y0c+1, x0c  ]
        s11 = sl[y0c+1, x0c+1]
        samp = s00*w00 + s10*w10 + s01*w01 + s11*w11
        samp = np.where(valid, samp, np.nan)
        mu = np.clip(samp + 1000.0, 0, None)
        pano[zi] = np.nansum(mu, axis=1)
    return pano, dZ, z_top, z_bot

def tonemap(pano, gamma=0.75, p_lo=0.5, p_hi=99.5):
    # Clip outliers, then map to full range
    lo = np.percentile(pano, p_lo)
    hi = np.percentile(pano, p_hi)
    v = np.clip((pano - lo) / (hi - lo), 0, 1)
    # S-curve: gamma-lifted midtones + slight sigmoid for punch
    v = np.power(v, gamma)
    # Soft sigmoid contrast boost
    v = 1.0 / (1.0 + np.exp(-((v - 0.5) * 5.0)))
    # Renormalize
    v = (v - v.min()) / max(1e-6, v.max() - v.min())
    return (v * 255).astype(np.uint8)

def main():
    if len(sys.argv) < 2:
        print("usage: pano_render.py <file.dcm> [out.png]"); sys.exit(1)
    dcm_path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(dcm_path)[0] + "_pano.png"
    t0 = time.time()

    ds = pydicom.dcmread(dcm_path)
    arr = ds.pixel_array.astype(np.int32)
    if arr.ndim == 2: arr = arr[None,...]
    slope = float(getattr(ds, "RescaleSlope", 1))
    intercept = float(getattr(ds, "RescaleIntercept", 0))
    spacing_z = float(getattr(ds, "SliceThickness", 1))
    px = getattr(ds, "PixelSpacing", None)
    if px is None:
        spacing_y = spacing_x = spacing_z
    else:
        spacing_y, spacing_x = float(px[0]), float(px[1])
    hu = arr * slope + intercept
    D, H, W = hu.shape
    print(f"[{time.time()-t0:5.1f}s] loaded {W}×{H}×{D} @ {spacing_x:.2f}×{spacing_y:.2f}×{spacing_z:.2f}mm")

    # Find the crown slice
    z_range = range(int(D*0.20), int(D*0.90))
    best_z = find_crown_slice(hu, z_range, enamel_th=2000)
    if best_z is None:
        best_z = find_crown_slice(hu, z_range, enamel_th=1500)
    if best_z is None:
        print("No crown slice found"); sys.exit(2)
    print(f"[{time.time()-t0:5.1f}s] crown slice Z={best_z}")

    # Collect tooth centroids — try the crown slice, then a couple of candidates around it
    candidates_z = [best_z, best_z+6, best_z-6, best_z+12, best_z-12]
    cents = None
    for zc in candidates_z:
        if zc < 0 or zc >= D: continue
        c = tooth_centroids(hu, zc, hu_th=2000, z_avg=2)
        if len(c) >= 10:
            cents = c; best_z = zc; break
    if cents is None or len(cents) < 6:
        cents = tooth_centroids(hu, best_z, hu_th=1500, z_avg=3, min_size=20, max_size=8000)
    if len(cents) < 6:
        print(f"Only {len(cents)} tooth centroids found — falling back"); sys.exit(3)
    print(f"[{time.time()-t0:5.1f}s] tooth centroids: {len(cents)} at Z={best_z}")

    # Fit arch
    curve = fit_parabolic_arch(cents, n_samples=800)
    curve, arch_len_vox = arc_length_resample(curve, step_vox=0.5)
    arch_len_mm = arch_len_vox * spacing_x
    print(f"[{time.time()-t0:5.1f}s] arch length {arch_len_mm:.1f}mm, {len(curve)} samples")

    nx, ny = compute_normals(curve)

    # Render
    pano, dZ, z_top, z_bot = render_pano(hu, curve, nx, ny, spacing_x, spacing_z, slab_mm=15.0)
    print(f"[{time.time()-t0:5.1f}s] DRR {pano.shape}, z={z_top}..{z_bot}")

    img = tonemap(pano)

    # Aspect-correct resize
    width_mm = arch_len_mm
    height_mm = dZ * spacing_z
    target_w = 1800
    scale = target_w / max(1e-6, width_mm)
    out_w = int(width_mm * scale)
    out_h = int(height_mm * scale)
    pil = Image.fromarray(img, "L").resize((out_w, out_h), Image.LANCZOS)

    # Radiology convention: patient's Right on viewer's LEFT.
    # Planmeca DICOM axial: +X is typically patient Left. Curve direction after PCA may be either.
    # Flip unless curve progresses from high-x (patient L) to low-x (patient R):
    if curve[0,0] < curve[-1,0]:
        pil = pil.transpose(Image.FLIP_LEFT_RIGHT)

    # Unsharp mask for clinical-pano edge detail (Romexis-style sharpness)
    pil = pil.filter(ImageFilter.UnsharpMask(radius=1.5, percent=120, threshold=2))
    # Autocontrast final stretch
    pil = ImageOps.autocontrast(pil, cutoff=(0.5, 0.25))

    pil.save(out_path)
    print(f"[{time.time()-t0:5.1f}s] ✓ saved {out_path}  ({out_w}×{out_h}px, {width_mm:.0f}×{height_mm:.0f}mm)")
    os.system(f'open "{out_path}"')

if __name__ == "__main__":
    main()
