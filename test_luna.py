import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
import os

# Path to subset0
folder = "./subset0/subset0"


# Find first .mhd file
files = [f for f in os.listdir(folder) if f.endswith(".mhd")]
first_scan = os.path.join(folder, files[0])

print("Loading:", first_scan)

# Read CT scan
image = sitk.ReadImage(first_scan)
array = sitk.GetArrayFromImage(image)

print("CT Shape:", array.shape)

# Show middle slice
middle_slice = array[array.shape[0] // 2]
plt.imshow(middle_slice, cmap="gray")
plt.title("Middle Slice")
plt.axis("off")
plt.show()
