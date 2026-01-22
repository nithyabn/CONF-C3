
import cv2
import numpy as np,matplotlib.pyplot as plt


import cv2
import numpy as np,math

# score level fusion
def iscore_level_fusion(scf, scr):
    def chebyshev_map(ck):
        return  math.cos(0.5*math.acos(ck))#math.sin(np.pi * ck)

    import random
    scf_ac = scf[0][0]
    scr_ac = scr[0][0]

    w1 = chebyshev_map(scf_ac)
    w2 = chebyshev_map(scr_ac)
    if w1 < w2:
        W1 = 1 - w1
        W2 = w1
    else:
        W1 = w2
        W2 = 1 - w2

    scf, scr = scf[1], scr[1]
    minscf, maxscf, meanscf, std_scf, med_scf = np.min(scf), np.max(scf), np.mean(scf), np.std(scf),np.median(scf)
    minscr, maxscr, meanscr, std_scr, med_scr = np.min(scr), np.max(scr), np.mean(scr), np.std(scr), np.median(scr)

    Scfi = (scf - minscf / (maxscf - minscf)   * np.array(scf -med_scf))
    Scri = (scr - minscr / (maxscr - minscr)* (np.array(scr -med_scr)))
    ### updated score level fusion ###
    sf = np.round(np.sum((W1 * Scfi, (W2) * Scri), axis=0))
    return sf


m11, m12=[[0.91,0.0],[0,1,2,3,2]],[[0.88,0.2],[0,2,1,3,2]]
res =iscore_level_fusion(m11, m12)




#####################################

def conv_gabor_filter():
    def apply_gabor_filter(image, frequency, theta, sigma_x, sigma_y):
        # Create a Gabor kernel
        kernel = cv2.getGaborKernel((21, 21), sigma_x, sigma_y, theta, frequency, 0, ktype=cv2.CV_64F)

        # Apply the Gabor kernel to the image
        filtered_image = cv2.filter2D(image, cv2.CV_8U, kernel)

        return filtered_image

    # Load the image
    image = cv2.imread('1.JPG', cv2.IMREAD_GRAYSCALE)

    # Define Gabor filter parameters
    frequency = 0.6  # Adjust the frequency as needed
    theta = np.pi/4  # Adjust the orientation angle as needed
    sigma_x = 5      # Adjust the standard deviation in the x-direction
    sigma_y = 5      # Adjust the standard deviation in the y-direction

    # Apply the Gabor filter
    filtered_image = apply_gabor_filter(image, frequency, theta, sigma_x, sigma_y)

    # Display the filtered image
    cv2.imshow('Gabor Filtered Image', filtered_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return filtered_image



# conv_gabor_filter()
#



import cv2
import numpy as np, math




def compute_local_orientation(image, block_size):
    # Step 1: Divide the image into blocks
    rows, cols = image.shape
    block_height, block_width = block_size
    num_blocks_x = cols // block_width
    num_blocks_y = rows // block_height

    orientations = np.zeros((num_blocks_y, num_blocks_x), dtype=float)

    for i in range(num_blocks_y):
        for j in range(num_blocks_x):
            # Step 2: Compute gradients (Gx and Gy) at each pixel in the block
            block = image[i * block_height: (i + 1) * block_height, j * block_width: (j + 1) * block_width]
            gradient_x = cv2.Sobel(block, cv2.CV_64F, 1, 0, ksize=3)
            gradient_y = cv2.Sobel(block, cv2.CV_64F, 0, 1, ksize=3)

            # Step 3: Estimate the local orientation
            # orientation = np.arctan2(np.sum(gradient_y), np.sum(gradient_x)) / 2.0
            orientation = math.atan(np.sum(
                (np.sum(2 * gradient_x), np.sum(gradient_y)) / (
                            np.sum(gradient_x ** 2) - np.sum(gradient_y ** 2)))) / 2.0  # updated

            orientations[i, j] = orientation

    return orientations

# Load the fingerprint image
image = cv2.imread('1.JPG', cv2.IMREAD_GRAYSCALE)

# Define block size
block_size = (3, 3)  # Adjust the block size as needed

# Compute local orientations
local_orientations = compute_local_orientation(image, block_size)

# local_orientations now contains the estimated local orientations block-wise

import cv2
import numpy as np
import matplotlib.pyplot as plt


def apply_gabor_filter(image, block_size, orientations, frequency, sigma):
    filtered_image = np.zeros(image.shape, dtype=float)
    rows, cols = image.shape
    block_height, block_width = block_size
    num_blocks_x = cols // block_width
    num_blocks_y = rows // block_height

    for i in range(num_blocks_y):
        for j in range(num_blocks_x):
            block = image[i * block_height: (i + 1) * block_height, j * block_width: (j + 1) * block_width]

            orientation = orientations[i, j]
            gabor_kernel = cv2.getGaborKernel((block_width, block_height), sigma, orientation, frequency, 0.5, 0)
            filtered_block = cv2.filter2D(block, cv2.CV_64F, gabor_kernel)

            filtered_image[i * block_height: (i + 1) * block_height,
            j * block_width: (j + 1) * block_width] = filtered_block

    return filtered_image


# Load the fingerprint image

# Define block size
# block_size = (2, 2)
# Load or compute local orientations (local_orientations) for the image

# Define Gabor filter parameters
frequency = 1.0
sigma = 2.0
# Apply Gabor filter with local orientations
filtered_image = apply_gabor_filter(image, block_size, local_orientations, frequency, sigma)
# Display the filtered image
plt.imshow(filtered_image)
plt.title("Filtered Image")
plt.show()

# g_filter =build_prop_gaborfilters()


a=1
def compute_lbp(image, radius, num_points):
    from skimage.feature import local_binary_pattern
    lbp_image = local_binary_pattern(image, num_points, radius, method='uniform')
    lbp_hist, _ = np.histogram(lbp_image.ravel(), bins=np.arange(0, num_points + 3), range=(0, num_points + 2))
    lbp_hist = lbp_hist.astype("float")
    lbp_hist /= (lbp_hist.sum() + 1e-5)  # Normalize the histogram
    return lbp_hist

def proposed_lgbphs(image, num_samples, num_segments, radius, frequency, bin_counts):
    # Step 1: Preprocess the image
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 2: Create Gabor filters
    filters = []
    for theta in np.linspace(0, np.pi, num_samples, endpoint=False):
        kernel = cv2.getGaborKernel((radius, radius), frequency, theta, 1, 0, 0)
        filters.append(kernel)

    # Step 3: Apply Gabor filters to the image
    filtered_responses = [cv2.filter2D(gray_image, cv2.CV_8UC3, f) for f in filters]

    # Step 4: Compute LBP for each segment
    rows, cols = filtered_responses[0].shape
    lgbphs_features = []
    for i in range(num_segments):
        y1 = i * (rows // num_segments)
        y2 = (i + 1) * (rows // num_segments)
        for j in range(num_samples):
            x1 = j * (cols // num_samples)
            x2 = (j + 1) * (cols // num_samples)
            segment = np.zeros((radius, radius), dtype=np.uint8)
            for k in range(radius):
                for l in range(radius):
                    segment[k, l] = filtered_responses[k][y1:y2, x1:x2].mean()
            # lbp = cv2.LBP(segment, bin_counts)
            radius = 1
            num_points = 8 * radius
            lbp_features = compute_lbp(segment, radius, num_points)
            lgbphs_features.extend(lbp_features)

    return np.array(lgbphs_features, dtype=np.float32)

# def conventional_compute_lgbphs(image, num_samples, num_segments, radius, frequency, bin_counts):
#     # Step 1: Preprocess the image
#     gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
#
#     # Step 2: Create Gabor filters
#     filters = []
#     for theta in np.linspace(0, np.pi, num_samples, endpoint=False):
#         kernel = cv2.getGaborKernel((radius, radius), frequency, theta, 1, 0, 0)
#         filters.append(kernel)
#
#     # Step 3: Apply Gabor filters to the image
#     filtered_responses = [cv2.filter2D(gray_image, cv2.CV_8UC3, f) for f in filters]
#
#     # Step 4: Compute LBP for each segment
#     rows, cols = filtered_responses[0].shape
#     lgbphs_features = []
#     for i in range(num_segments):
#         y1 = i * (rows // num_segments)
#         y2 = (i + 1) * (rows // num_segments)
#         for j in range(num_samples):
#             x1 = j * (cols // num_samples)
#             x2 = (j + 1) * (cols // num_samples)
#             segment = np.zeros((radius, radius), dtype=np.uint8)
#             for k in range(radius):
#                 for l in range(radius):
#                     segment[k, l] = filtered_responses[k][y1:y2, x1:x2].mean()
#             # lbp = cv2.LBP(segment, bin_counts)
#             radius = 1
#             num_points = 8 * radius
#             lbp_features = compute_lbp(segment, radius, num_points)
#             lgbphs_features.extend(lbp_features)
#
#     return np.array(lgbphs_features, dtype=np.float32)

# Load an image
image = cv2.imread('1.JPG')

# Define LGBPHS parameters
num_samples = 8
num_segments = 4
radius = 8
frequency = 0.6
bin_counts = 256

# Compute LGBPHS features
lgbphs_features = conventional_compute_lgbphs(image, num_samples, num_segments, radius, frequency, bin_counts)

# lgbphs_features now contains the LGBPHS feature vector for the image



###############################################
import numpy as np

def cdf(data):
    # Calculate the cumulative distribution
    unique_values, counts = np.unique(data, return_counts=True)
    cumulative_counts = np.cumsum(counts)
    total_count = np.sum(counts)
    cdf = cumulative_counts / total_count
    return cdf


# Assuming you have data for N and counts (you should replace these with your data)
N = np.array([1, 2, 3, 4, 5])
counts = np.array([10, 20, 30, 40, 60])
newT = 0  # Initialize newT
oldT = 1  # Initialize oldT
i = 0  # Initialize i

while abs(newT - oldT) == 1:
    N_below = N <= newT
    N_above = N > newT

    if np.any(N_below):
        mu2 = np.cumsum(counts[N_below])
        # mu2 = cdf(counts[N_below])
        mu2=mu2/np.max(mu2)
        MBT = np.sum(N[N_below] * counts[N_below]) / mu2[-1]
    else:
        mu2 = np.array([0])
        MBT = 0

    if np.any(N_above):
        mu3 = np.cumsum(counts[N_above])
        mu3=mu3 *np.std(mu3)
        # mu3 = cdf(counts[N_above])
        MAT = np.sum(N[N_above] * counts[N_above]) / mu3[-1]
    else:
        mu3 = np.array([0])
        MAT = 0

    oldT = newT  # Update oldT
    newT = (MAT + MBT) / 2  # Calculate newT
    i += 1

# The variables mu2, MBT, mu3, and MAT will be updated in the loop, and the loop will continue until abs(newT - oldT) is no longer equal to 1.

print(oldT,newT)


