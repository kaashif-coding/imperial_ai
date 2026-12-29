"""
Append each week's new (input, output) pair to each function's existing
.npy files.

Each week: add a new entry to the `weeks` dictionary below (copy the values
from the email, in Function 1 -> 8 order), then run this script before
compute_all_queries.py. It is safe to re-run: any (input, output) pair that
is already in the files is skipped.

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

# --- Weekly data: week number -> (8 inputs, 8 outputs), Function 1 -> 8 ---
weeks = {
    1: ([
        np.array([0.593220, 0.881356]),
        np.array([0.813559, 0.966102]),
        np.array([0.416667, 0.333333, 0.541667]),
        np.array([0.406863, 0.467406, 0.429753, 0.452384]),
        np.array([0.299819, 0.810892, 0.999108, 0.994635]),
        np.array([0.344861, 0.256363, 0.496530, 0.776213, 0.077734]),
        np.array([0.042079, 0.442993, 0.252227, 0.192031, 0.243311, 0.745455]),
        np.array([0.000441, 0.141408, 0.002014, 0.027526, 0.855212, 0.381535, 0.075849, 0.420913]),
    ], [-1.2752566952547017e-46, 0.010329637558293425, -0.03584366615693301,
        -0.8402833524101285, 2642.3386449207323, -0.38705999892677373,
        1.633862741346932, 9.8663687636541]),

    2: ([
        np.array([0.762712, 0.796610]),
        np.array([0.677966, 0.898305]),
        np.array([0.333333, 0.000000, 0.541667]),
        np.array([0.436013, 0.416305, 0.315606, 0.431708]),
        np.array([0.423915, 0.768388, 0.996361, 0.983487]),
        np.array([0.234512, 0.491969, 0.122340, 0.820606, 0.038577]),
        np.array([0.135011, 0.352687, 0.311913, 0.070196, 0.207284, 0.756211]),
        np.array([0.065376, 0.735412, 0.004793, 0.171499, 0.835374, 0.459132, 0.034125, 0.717182]),
    ], [8.025234978553625e-33, 0.5184746989499363, -0.11609163559219807,
        -0.2576031170180175, 2349.884984342567, -1.093519510160005,
        1.3739239975855386, 9.5487045152316]),

    3: ([
        np.array([0.808081, 0.707071]),
        np.array([0.666667, 0.959596]),
        np.array([0.705882, 1.000000, 0.000000]),
        np.array([0.454011, 0.494102, 0.290258, 0.396785]),
        np.array([0.782939, 0.953803, 0.977796, 0.981870]),
        np.array([0.315489, 0.014010, 0.970854, 0.997238, 0.006493]),
        np.array([0.007920, 0.357174, 0.019714, 0.159951, 0.213547, 0.577155]),
        np.array([0.014024, 0.168140, 0.005509, 0.884374, 0.737907, 0.980787, 0.150002, 0.107344]),
    ], [-2.5752425034730715e-27, 0.45659273665631883, -0.1480836814748771,
        -2.7788365022925414, 4649.706517280613, -0.9904097759595457,
        1.2628769055343123, 9.1367334929939]),

    4: ([
        np.array([0.313131, 0.181818]),
        np.array([0.737374, 0.878788]),
        np.array([0.529412, 0.676471, 0.617647]),
        np.array([0.423478, 0.397730, 0.407769, 0.412991]),
        np.array([0.972031, 0.947082, 0.951758, 0.940714]),
        np.array([0.185465, 0.009532, 0.618733, 0.448156, 0.035065]),
        np.array([0.001861, 0.211872, 0.322106, 0.285037, 0.267449, 0.856424]),
        np.array([0.488883, 0.031742, 0.029346, 0.444910, 0.822839, 0.043715, 0.059718, 0.078829]),
    ], [3.1842208996806972e-49, 0.42077117092090116, -0.06759501554093839,
        0.5975089347854241, 5605.018957509805, -1.012468478939406,
        1.9152443167889646, 9.2912126674524]),
    5: ([
            np.array([0.414141, 0.040404]),
            np.array([0.727273, 0.101010]),
            np.array([0.882353, 0.941176, 0.882353]),
            np.array([0.451953, 0.368378, 0.392392, 0.426944]),
            np.array([0.976997, 0.918130, 0.958443, 0.928976]),
            np.array([0.316774, 0.064307, 0.490664, 0.979292, 0.528203]),
            np.array([0.109012, 0.020368, 0.025510, 0.328178, 0.035665, 0.999534]),
            np.array([0.081702, 0.387001, 0.005773, 0.181509, 0.054256, 0.063616, 0.090950, 0.938519]),
        ], [-9.932091096664716e-102, 0.4410157130671031, -0.06314222000770296,
            -0.04655881038963683, 5256.251031713884, -1.2828641782341454,
            0.2659139772112082, 9.3921296641629]),
    6: ([
            np.array([0.505051, 0.090909]),
            np.array([0.696970, 0.181818]),
            np.array([0.999999, 0.617647, 0.794118]),
            np.array([0.347802, 0.381736, 0.424857, 0.458563]),
            np.array([0.946817, 0.996528, 0.967374, 0.841271]),
            np.array([0.467396, 0.503338, 0.660322, 0.564555, 0.001384]),
            np.array([0.061991, 0.268426, 0.710008, 0.334335, 0.241649, 0.939592]),
            np.array([0.130916, 0.143230, 0.254109, 0.054347, 0.942098, 0.994216, 0.060440, 0.908534]),
        ], [-1.2892168133867532e-81, 0.5210071045152498, -0.07879936819977441,
            -0.18895626318480607, 5088.205022605987, -0.49796866812849805,
            1.7518714375201156, 9.6398652553624]),
    7: ([
            np.array([0.666667, 0.969697]),
            np.array([0.959596, 0.000000]),
            np.array([0.676471, 0.999999, 0.647059]),
            np.array([0.440986, 0.408412, 0.413017, 0.396005]),
            np.array([0.958282, 0.858005, 0.953880, 0.999917]),
            np.array([0.319684, 0.511118, 0.750611, 0.994947, 0.031593]),
            np.array([0.049347, 0.132532, 0.638371, 0.024379, 0.572674, 0.978644]),
            np.array([0.206273, 0.069134, 0.246752, 0.047170, 0.930259, 0.256890, 0.084021, 0.168675]),
        ], [5.614721760619814e-84, -0.06530428761421206, -0.1421823649433427,
            0.293266136331479, 5262.858677367034, -0.7706133216347993,
            0.42561741642900863, 9.806313133489]),
}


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
    start = X.shape[0]

    for wk in sorted(weeks):
        new_x = weeks[wk][0][i - 1]
        new_y = weeks[wk][1][i - 1]

        assert new_x.shape[0] == X.shape[1], (
            f"Function {i}: week {wk} point has {new_x.shape[0]} dims, "
            f"expected {X.shape[1]}"
        )

        # Skip if this exact (x, y) pair is already anywhere in the data
        already_there = any(
            np.allclose(X[r], new_x) and np.isclose(Y[r], new_y)
            for r in range(X.shape[0])
        )
        if already_there:
            continue

        X = np.vstack([X, new_x])
        Y = np.append(Y, new_y)
        print(f"Function {i}: added week {wk}")

    np.save(inputs_path, X)
    np.save(outputs_path, Y)
    print(f"Function {i}: {start} -> {X.shape[0]} points\n")

print("Done. Now re-run compute_all_queries.py to get this week's next query points.")