import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
import os


def shift2d_nofill(img, dy, dx, fill_value=-1024):
    """
    Shift a 2D image by (dy, dx) WITHOUT wrap-around.
    Out-of-bounds filled with fill_value (air ~ -1024 HU).
    """
    h, w = img.shape
    out = np.full_like(img, fill_value)


    # Source ranges
    y_src0 = max(0, -dy)
    y_src1 = min(h, h - dy)
    x_src0 = max(0, -dx)
    x_src1 = min(w, w - dx)


    # Destination ranges
    y_dst0 = max(0, dy)
    y_dst1 = min(h, h + dy)
    x_dst0 = max(0, dx)
    x_dst1 = min(w, w + dx)


    out[y_dst0:y_dst1, x_dst0:x_dst1] = img[y_src0:y_src1, x_src0:x_src1]
    return out


def corrupt_chunk_shift(volume, pct=0.2, max_shift_px=8, seed=None, fill_value=-1024):
    """
    Corrupt a contiguous chunk of slices by shifting them (simulating patient motion).
    volume: (z, y, x)
    pct: fraction of slices to corrupt
    """
    rng = np.random.default_rng(seed)
    z, y, x = volume.shape


    L = max(1, int(round(pct * z)))      # how many slices corrupted
    start = int(rng.integers(0, z - L + 1))
    end = start + L


    dy = int(rng.integers(-max_shift_px, max_shift_px + 1))
    dx = int(rng.integers(-max_shift_px, max_shift_px + 1))


    corrupted = volume.copy()


    mask = np.zeros(z, dtype=np.uint8)
    mask[start:end] = 1


    for k in range(start, end):
        corrupted[k] = shift2d_nofill(corrupted[k], dy, dx, fill_value=fill_value)


    info = {"start": start, "end": end, "dy": dy, "dx": dx, "pct": pct}
    return corrupted, mask, info


def window_ct(img2d, level=-600, width=1500):
    """
    Simple CT windowing (good for lungs).
    Returns image clipped to [level-width/2, level+width/2]
    """
    low = level - width / 2
    high = level + width / 2
    return np.clip(img2d, low, high), low, high




# ------------------ Load ONE scan ------------------


folder = "./subset0/subset0"
files = [f for f in os.listdir(folder) if f.endswith(".mhd")]
files.sort()


first_scan = os.path.join(folder, files[0])
print("Loading:", first_scan)


image = sitk.ReadImage(first_scan)
volume = sitk.GetArrayFromImage(image).astype(np.int16)  # (z,y,x)
print("CT Shape:", volume.shape)


# ------------------ Corrupt it ------------------


corrupted_volume, slice_mask, info = corrupt_chunk_shift(
    volume, pct=0.2, max_shift_px=125, seed=42
)


print("Corruption info:", info)


# Print which slices got corrupted
corrupted_indices = np.where(slice_mask == 1)[0]
print("Corrupted slice indices:", corrupted_indices.tolist())
print("Corrupted slice count:", int(slice_mask.sum()))


# ------------------ Pick ONE corrupted slice to show ------------------


k = int(corrupted_indices[0])  # first corrupted slice
print("Showing slice:", k)


orig2d = volume[k]
corr2d = corrupted_volume[k]
diff2d = corr2d.astype(np.int32) - orig2d.astype(np.int32)


# Window for better viewing (lungs)
orig_w, vmin, vmax = window_ct(orig2d, level=-600, width=1500)
corr_w, _, _ = window_ct(corr2d, level=-600, width=1500)


# ------------------ Visualize BEFORE / AFTER / DIFF ------------------


plt.figure(figsize=(14, 5))


plt.subplot(1, 3, 1)
plt.imshow(orig_w, cmap="gray", vmin=vmin, vmax=vmax)
plt.title(f"Original (slice {k})")
plt.axis("off")


plt.subplot(1, 3, 2)
plt.imshow(corr_w, cmap="gray", vmin=vmin, vmax=vmax)
plt.title(f"Corrupted (slice {k})")
plt.axis("off")


plt.subplot(1, 3, 3)
plt.imshow(np.abs(diff2d), cmap="gray")
plt.title("ABS Difference (easier to see change)")
plt.axis("off")


plt.tight_layout()
plt.show()


# ------------------ Optional: Save corrupted scan ------------------
# Uncomment if you want to write it to disk


# corrupted_image = sitk.GetImageFromArray(corrupted_volume)
# corrupted_image.SetSpacing(image.GetSpacing())
# corrupted_image.SetOrigin(image.GetOrigin())
# corrupted_image.SetDirection(image.GetDirection())
# out_path = "./subset0/corrupted_example.mhd"
# sitk.WriteImage(corrupted_image, out_path)
# print("Saved corrupted scan to:", out_path)
