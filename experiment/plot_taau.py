"""TAAU quality figure (PSNR/SSIM vs. native) from the screenshots taken by taau_shots.ps1."""
from pathlib import Path
HERE = Path(__file__).resolve().parent
RES, DOC = HERE / 'results', HERE.parent / 'doc'
import sys, numpy as np
from PIL import Image
def gaussian_filter(a, sigma):
    r = int(round(3.5 * sigma)); x = np.arange(-r, r + 1); k = np.exp(-x**2 / (2 * sigma**2)); k /= k.sum()
    p = np.pad(a, r, mode='reflect')
    p = np.apply_along_axis(lambda v: np.convolve(v, k, 'valid'), 0, p)
    return np.apply_along_axis(lambda v: np.convolve(v, k, 'valid'), 1, p)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
out = sys.argv[1] if len(sys.argv) > 1 else DOC / 'taau-quality.png'
img = {s: np.asarray(Image.open(RES / 'taau' / f'scale{s}.png').convert('RGB')).astype(np.float64) / 255 for s in (1, 2, 3, 4)}
def lum(x): return x @ np.array([0.2126, 0.7152, 0.0722])
def ssim(a, b, s=1.5):
    C1, C2 = 0.01**2, 0.03**2
    mu_a, mu_b = gaussian_filter(a, s), gaussian_filter(b, s)
    va = gaussian_filter(a*a, s) - mu_a**2; vb = gaussian_filter(b*b, s) - mu_b**2; cov = gaussian_filter(a*b, s) - mu_a*mu_b
    return float(np.mean(((2*mu_a*mu_b + C1)*(2*cov + C2)) / ((mu_a**2 + mu_b**2 + C1)*(va + vb + C2))))
ref = img[1]
# Crop: the smoke edge left of the sphere.
y0, x0, n = 200, 150, 192
metrics = {}
for s in (2, 3, 4):
    mse = np.mean((img[s] - ref)**2)
    c = (slice(y0, y0+n), slice(x0, x0+n))
    msec = np.mean((img[s][c] - ref[c])**2)
    metrics[s] = (10*np.log10(1/mse), ssim(lum(img[s]), lum(ref)), 10*np.log10(1/msec), ssim(lum(img[s][c]), lum(ref[c])))
    print(f'1/{s}: full PSNR {metrics[s][0]:.2f} dB SSIM {metrics[s][1]:.4f} | crop PSNR {metrics[s][2]:.2f} dB SSIM {metrics[s][3]:.4f}')
fig, axes = plt.subplots(2, 4, figsize=(12, 6.4))
for i, s in enumerate((1, 2, 3, 4)):
    axes[0, i].imshow(img[s]); axes[0, i].add_patch(plt.Rectangle((x0, y0), n, n, fill=False, ec='#f47230', lw=1.5))
    axes[1, i].imshow(img[s][y0:y0+n, x0:x0+n], interpolation='nearest')
    t = 'Native (1/1), reference' if s == 1 else f'1/{s}: PSNR {metrics[s][0]:.1f} dB, SSIM {metrics[s][1]:.3f}'
    axes[0, i].set_title(t, fontsize=9.5, color='#191919')
    if s > 1: axes[1, i].set_title(f'crop: PSNR {metrics[s][2]:.1f} dB, SSIM {metrics[s][3]:.3f}', fontsize=9, color='#666666')
    for ax in axes[:, i]: ax.set_xticks([]); ax.set_yticks([])
axes[1, 0].set_ylabel('Crop (192 × 192 px)', fontsize=9, color='#666666')
fig.tight_layout(); fig.savefig(out, dpi=110, facecolor='white'); print('saved', out)
