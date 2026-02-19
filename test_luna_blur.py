import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
import os
import math

# ------------------ Motion blur helpers ------------------

def motion_blur_kernel(length=15, angle_deg=0):
    """
    Create a 2D motion blur kernel (a line) of given length and angle.
    length: odd-ish is nice (e.g., 9, 15, 21)
    angle_deg: 0 = horizontal blur, 90 = vertical blur
    """
    length = int(length)
    if length < 1:
        length = 1

    # Kernel size: make it square and large enough
    k = np.zeros((length, length), dtype=np.float32)
    center = length // 2

    angle = np.deg2rad(angle_deg)
    cos_a, sin_a = np.cos(angle), np.sin(angle)

    # Draw a line through the center
    for t in range(-center, center + 1):
        y = int(round(center + t * sin_a))
        x = int(round(center + t * cos_a))
        if 0 <= y < length and 0 <= x < length:
            k[y, x] = 1.0

    k /= np.sum(k) if np.sum(k) != 0 else 1.0
    return k


def fft_convolve2d(image2d, kernel2d):
    """
    Fast 2D convolution using FFT (numpy only).
    Returns same size as image2d.
    """
    img = image2d.astype(np.float32)
    ker = kernel2d.astype(np.float32)

    H, W = img.shape
    kh, kw = ker.shape

    # pad kernel to image size
    pad = np.zeros((H, W), dtype=np.float32)
    pad[:kh, :kw] = ker

    # shift kernel so it's centered
    pad = np.roll(pad, -kh // 2, axis=0)
    pad = np.roll(pad, -kw // 2, axis=1)

    # FFT convolution
    F_img = np.fft.fft2(img)
    F_ker = np.fft.fft2(pad)
    out = np.fft.ifft2(F_img * F_ker).real
    return out


def corrupt_chunk_motion_blur(volume, pct=0.2, kernel_len=15, angle_deg=0, seed=42):
    """
    Blur a contiguous chunk of slices to simulate motion blur.
    volume: (z,y,x)
    pct: fraction of slices to blur (e.g., 0.2)
    """
    rng = np.random.default_rng(seed)
    z, y, x = volume.shape

    L = max(1, int(round(pct * z)))
    start = int(rng.integers(0, z - L + 1))
    end = start + L

    kernel = motion_blur_kernel(length=kernel_len, angle_deg=angle_deg)

    corrupted = volume.astype(np.float32).copy()
    mask = np.zeros(z, dtype=np.uint8)
    mask[start:end] = 1

    for k in range(start, end):
        corrupted[k] = fft_convolve2d(corrupted[k], kernel)

    info = {"start": start, "end": end, "pct": pct, "kernel_len": kernel_len, "angle_deg": angle_deg}
    return corrupted, mask, info


# ------------------ Load ONE scan ------------------

folder = "./subset0/subset0"
files = [f for f in os.listdir(folder) if f.endswith(".mhd")]
first_scan = os.path.join(folder, files[0])

print("Loading:", first_scan)

image = sitk.ReadImage(first_scan)
volume = sitk.GetArrayFromImage(image).astype(np.int16)  # (z,y,x)

print("CT Shape:", volume.shape)

# ------------------ Corrupt with motion blur ------------------

corrupted_volume, slice_mask, info = corrupt_chunk_motion_blur(
    volume,
    pct=0.2,          # blur 20% of slices
    kernel_len=21,    # strength of blur (try 11, 21, 31)
    angle_deg=20,     # direction of blur (0=horizontal, 90=vertical)
    seed=42
)

print("Corruption info:", info)
print("Corrupted slice count:", int(slice_mask.sum()))

# Pick a slice that is DEFINITELY corrupted (first corrupted slice)
s = info["start"]

orig = volume[s].astype(np.float32)
corr = corrupted_volume[s].astype(np.float32)
diff = np.abs(corr - orig)

# ------------------ Visualize before/after/diff ------------------

plt.figure(figsize=(14, 4))

plt.subplot(1, 3, 1)
plt.imshow(orig, cmap="gray")
plt.title(f"Original (slice {s})")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(corr, cmap="gray")
plt.title(f"Motion blurred (slice {s})")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(diff, cmap="gray")
plt.title("ABS Difference (easier to see)")
plt.axis("off")

plt.tight_layout()
plt.show()
