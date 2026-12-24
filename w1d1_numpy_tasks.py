import numpy as np
arr_1d=np.array([10,20,30,40])
arr_2d=np.array([[1,2,3],[4,5,6]])
arr_3d=np.array([[[1,2],[3,4],[5,6]]])
print("1D Shape:",arr_1d.shape)
print("2D Shape:",arr_2d.shape)
print("3D Shape:",arr_3d.shape)
print("\n--- Indexing & Slicing ---")
print("1D element at index 2:", arr_1d[2])
print("1D slice (index 1 to 3):", arr_1d[1:3])
print("2D element (row 1, col 2):", arr_2d[1, 2])
print("2D first column:", arr_2d[:, 0])

# 3. Built-in Array Functions
print("\n--- Built-in Arrays ---")
zeros_arr = np.zeros((2, 3))
ones_arr = np.ones((2, 3))
range_arr = np.arange(0, 10, 2)
print("Zeros:\n", zeros_arr)
print("Range:", range_arr)

# 4. Reshaping & Basic Operations
print("\n--- Reshaping & Math ---")
reshaped_arr = arr_1d.reshape(2, 2)
print("Reshaped 1D to 2x2:\n", reshaped_arr)
print("1D Array * 2:", arr_1d * 2)
print("Sum of 2D array:", np.sum(arr_2d))
print("Mean of 1D array:", np.mean(arr_1d))
print("\n--- Broadcasting & Vectorised Ops ---")
matrix = np.array([[1, 2, 3], [4, 5, 6]])
row_vec = np.array([10, 20, 30])
broadcast_sum = matrix + row_vec # Adds [10, 20, 30] to every row
vectorised_sq = matrix ** 2 # Squares every element without a loop
print("Broadcast Sum:\n", broadcast_sum)
print("Vectorised Square:\n", vectorised_sq)

# 6. Matrix Multiplication
print("\n--- Matrix Multiplication ---")
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
mat_mul = np.matmul(A, B) # or A @ B
print("Matrix Multiplication (A @ B):\n", mat_mul)

# 7. Statistics on Real CSV Dataset (data.csv)
print("\n--- CSV Dataset Statistics ---")
# Load numeric columns from data.csv (skipping header row)
data = np.genfromtxt("data.csv", delimiter=",", skip_header=1)
print("Mean:", np.nanmean(data, axis=0))
print("Standard Deviation:", np.nanstd(data, axis=0))
# Correlation between first two numeric columns (if at least 2 columns exist)
if data.ndim > 1 and data.shape[1] >= 2:
    valid = ~np.isnan(data[:, 0]) & ~np.isnan(data[:, 1])
    corr = np.corrcoef(data[valid, 0], data[valid, 1])[0, 1]
    print("Correlation (Col 0 vs Col 1):", corr)

