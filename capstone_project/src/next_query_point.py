"""
Append this week's new (input, output) pair to each function's existing
.npy files.

Each week: paste the new values from the email into new_inputs / new_outputs
below (in Function 1 -> 8 order), then run this script before
compute_all_queries.py.

Expects:
    data/
        function_1/  (input .npy, output .npy)
        function_2/
        ...
        function_8/
"""

import glob
import os
import numpy as np

# Anchor BASE_DIR to this script's own folder, so it works regardless of
# what directory PyCharm/the terminal happens to be running from.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, "..", "data")

# --- Paste this week's new data here, in Function 1 -> 8 order ---
new_inputs = [
    np.array([0.808081, 0.707071]),
    np.array([0.666667, 0.959596]),
    np.array([0.705882, 1.000000, 0.000000]),
    np.array([0.454011, 0.494102, 0.290258, 0.396785]),
    np.array([0.782939, 0.953803, 0.977796, 0.981870]),
    np.array([0.315489, 0.014010, 0.970854, 0.997238, 0.006493]),
    np.array([0.007920, 0.357174, 0.019714, 0.159951, 0.213547, 0.577155]),
    np.array([0.014024, 0.168140, 0.005509, 0.884374, 0.737907, 0.980787, 0.150002, 0.107344]),
]

new_outputs = [
    -2.5752425034730715e-27,
    0.45659273665631883,
    -0.1480836814748771,
    -2.7788365022925414,
    4649.706517280613,
    -0.9904097759595457,
    1.2628769055343123,
    9.1367334929939,
]


def find_file(folder, keyword):
    matches = [
        f for f in glob.glob(os.path.join(folder, "*.npy"))
        if keyword in os.path.basename(f).lower()
    ]
    if not matches:
        raise FileNotFoundError(f"No file containing '{keyword}' found in {folder}")
    return matches[0]


print(f"Looking for function folders under: {BASE_DIR}\n")

for i in range(1, 9):
    folder = os.path.join(BASE_DIR, f"function_{i}")
    if not os.path.isdir(folder):
        print(f"⚠️  Function {i}: folder NOT FOUND at {folder} — skipping")
        continue

    inputs_path = find_file(folder, "input")
    outputs_path = find_file(folder, "output")

    X = np.load(inputs_path)
    Y = np.load(outputs_path)

    new_x = new_inputs[i - 1]
    new_y = new_outputs[i - 1]

    assert new_x.shape[0] == X.shape[1], (
        f"Function {i}: new point has {new_x.shape[0]} dims, "
        f"expected {X.shape[1]}"
    )

    # Guard against accidentally re-running this script on the same week's
    # data — skip if this exact (x, y) pair is already the last row.
    if X.shape[0] > 0 and np.allclose(X[-1], new_x) and np.isclose(Y[-1], new_y):
        print(f"Function {i}: last point already matches new data — skipping "
              f"(already appended, {X.shape[0]} points)")
        continue

    X_updated = np.vstack([X, new_x])
    Y_updated = np.append(Y, new_y)

    np.save(inputs_path, X_updated)
    np.save(outputs_path, Y_updated)

    print(f"Function {i}: {X.shape[0]} -> {X_updated.shape[0]} points "
          f"(added {new_x}, {new_y})")

print("\nDone. Now re-run compute_all_queries.py to get this week's next query points.")