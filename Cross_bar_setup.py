import numpy as np
import matplotlib.pyplot as plt

# Init Parameters from README
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

# each memory cell, VO, as tiny resitor(where resistance is adjustable)
# keeps its latest value

# conductance is inverse of resisitance
# resistance, resists current flow

# pulse, short voltage kicks that nudges conductance up (SET) or down (RESET)



# [2] devices ranges from 10 to 100 uS, init as lowest conductance allowed
G_min = 10e-6

# 10 * window = 100, times bigger the highest conductance is than lowest
# "range" for storing values
window = 10

G_max = G_min * window


# Voltage, small voltage applied to test cell, w/o changing much
V_read = 0.1


#alpha is the step size, how big a nudge is from each pulse
# e.g. alpha =0.07 means pulse moves 7% towards SET or RESET
# SET: ceiling, RESET: floor
# percentage of distance remaining, steps gets smaller as limit approaches
# less distance to cover

# 0.07 comes from paper[1], where calue used to train 40 pulses
# from [1] 40 small steps to cover 95%, 
# device 2, moves in small steps, for fine-tuning
# alpha = 1-0.05^(1/40), 40 seps to 0.95, 1.00-0.95 = 0.05
# eqn general name is geometric decay
# follows [1], uses 95% as well, should be ok if its close to 100 but not 100
# if its 100, alpha = 1, then instant to ceiling not gradual
D2_alpha_set = 0.07
D2_alpha_reset = 0.07

#D1 has gradual steps for RESET, but big steps for SET
# its to test if device can accurately store values if only big steps are allowed
D1_alpha_reset = 0.07
D1_alpha_set = [0.3, 0.6, 0.9]

pulses_applied = 40

tolerance = 0.01

max_pulses = 100

# helper fucntions
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

#set pulse, add the stepped pulse to device
def set_pulse(G, alpha_set, G_max):
    return G + alpha_set * (G_max - G)

def reset_pulse(G, alpha_reset, G_min):
    return G - alpha_reset * (G - G_min)

# since V=IR, R inverse of G, reads current, read returns current in Amperes
def read_device(G, V_read):
    return G * V_read

# write-verify loop, read -> compare -> pulse up or down -> repeat
# stops when within tolerance of target or out of pulses
# SET, RESET here are the alpha step sizes
def verification(G, target, SET, RESET, G_min, G_max, tolerance, max_pulses):
    pulses = 0
    while (abs(G-target)>(tolerance*target))and(pulses<max_pulses):
        if G < target:
            G=set_pulse(G, SET, G_max)
        else:
            G=reset_pulse(G, RESET, G_min)
        pulses += 1
    # outside the loop, so it runs once at the end (and also when 0 pulses needed)
    error = (G-target)/target
    output = [G,pulses,error]
    return output

# first test
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

def pulse_test_1(alpha_set, alpha_reset, G_min, G_max, num_of_pulses):
    
    G = G_min
    history = [G]
    
    for i in range(num_of_pulses):
        G = set_pulse(G, alpha_set, G_max)
        history.append(G)
        
    for i in range (num_of_pulses):
        G = reset_pulse(G, alpha_reset, G_min)
        history.append(G)
        
    return history


# stores D2 test as 1D array
D2_test = pulse_test_1(D2_alpha_set, D2_alpha_reset, G_min, G_max, pulses_applied)

# save as a graph
index = range(len(D2_test))
G_in_micro = np.array(D2_test)/1e-6
plt.plot(index, G_in_micro, label="D2 Test")
plt.xlabel("Pulses No.")
plt.ylabel("G (µS)")
plt.legend()
plt.savefig("D2_pulse_curves.png", dpi=150)
plt.show()
plt.close()

for i in range(len(D1_alpha_set)):

    D1_test = pulse_test_1(D1_alpha_set[i], D1_alpha_reset, G_min, G_max, pulses_applied)

    # save as a graph
    index = range(len(D1_test))
    G_in_micro = np.array(D1_test)/1e-6
    plt.plot(index, G_in_micro, label=f"D1 Test (alpha_set = {D1_alpha_set[i]})")
    plt.xlabel("Pulses No.")
    plt.ylabel("G (µS)")
    plt.legend()
    plt.savefig(f"D1_{i}_pulse_curves.png", dpi=150)
    plt.show()
    plt.close()

# combined plot, D2 and all D1 on one graph (README results: D1 vs D2 pulse curves)
D2_test = pulse_test_1(D2_alpha_set, D2_alpha_reset, G_min, G_max, pulses_applied)
plt.plot(range(len(D2_test)), np.array(D2_test)/1e-6, label="D2")
for i in range(len(D1_alpha_set)):
    D1_test = pulse_test_1(D1_alpha_set[i], D1_alpha_reset, G_min, G_max, pulses_applied)
    plt.plot(range(len(D1_test)), np.array(D1_test)/1e-6, label=f"D1 (alpha_set = {D1_alpha_set[i]})")
plt.axvline(pulses_applied, linestyle="--", color="grey")
plt.xlabel("Pulses No.")
plt.ylabel("G (µS)")
plt.legend()
plt.savefig("D1_vs_D2_pulse_curves.png", dpi=150)
plt.show()
plt.close()


# Second test, write-verify on one cell
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

# each test is (name, alpha_set, alpha_reset, target), all start at G_min
single_tests = [
    ("D2", D2_alpha_set, D2_alpha_reset, 50e-6),
    ("D2", D2_alpha_set, D2_alpha_reset, 80e-6),
    ("D1 0.3", 0.3, D1_alpha_reset, 50e-6),
    ("D1 0.9", 0.9, D1_alpha_reset, 80e-6),
    ("D1 0.9", 0.9, D1_alpha_reset, 50e-6),   # expected to hit max pulses, overshoots and bounces
]

print("single cell write-verify")
for name, a_set, a_reset, target in single_tests:
    output = verification(G_min, target, a_set, a_reset, G_min, G_max, tolerance, max_pulses)
    print(f"{name}: target {target/1e-6:.0f} µS -> {output[0]/1e-6:.2f} µS, "
          f"{output[1]} pulses, error {output[2]*100:.2f} %")


# Third test, 8 x 8 array with random targets
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

# fixed seed so every run gives same targets
rng = np.random.default_rng(0)

array_size = 8

# device presets as list of (name, alpha_set, alpha_reset), D2 first (default)
devices = [("D2", D2_alpha_set, D2_alpha_reset)]
for i in range(len(D1_alpha_set)):
    devices.append((f"D1 {D1_alpha_set[i]}", D1_alpha_set[i], D1_alpha_reset))


# programs every cell of a target array, one cell at a time with verification
# every cell starts at G_min, returns programmed G, pulses used and error per cell
def program_array(targets, alpha_set, alpha_reset, G_min, G_max, tolerance, max_pulses):
    G_array = np.zeros(targets.shape)
    pulses_array = np.zeros(targets.shape)
    error_array = np.zeros(targets.shape)
    for i in range(targets.shape[0]):
        for j in range(targets.shape[1]):
            output = verification(G_min, targets[i, j], alpha_set, alpha_reset,
                                  G_min, G_max, tolerance, max_pulses)
            G_array[i, j] = output[0]
            pulses_array[i, j] = output[1]
            error_array[i, j] = output[2]
    return G_array, pulses_array, error_array


# random targets anywhere between floor and ceiling, never outside or cell cant reach it
targets = rng.uniform(G_min, G_max, (array_size, array_size))

print("\n8 x 8 array, random targets")
all_errors = []
all_pulses = []
for name, a_set, a_reset in devices:
    G_array, pulses_array, error_array = program_array(targets, a_set, a_reset,
                                                       G_min, G_max, tolerance, max_pulses)
    within = np.mean(np.abs(error_array) <= tolerance) * 100
    print(f"{name}: mean pulses {pulses_array.mean():.1f}, max pulses {pulses_array.max():.0f}, "
          f"within 1 %: {within:.0f} % of cells, worst error {np.abs(error_array).max()*100:.1f} %")
    all_errors.append(error_array.flatten() * 100)
    all_pulses.append(pulses_array.flatten())

# histogram of final errors
for i in range(len(devices)):
    plt.hist(all_errors[i], bins=30, alpha=0.5, label=devices[i][0])
plt.xlabel("Final error (%)")
plt.ylabel("No. of cells")
plt.legend()
plt.savefig("programming_error_hist.png", dpi=150)
plt.show()
plt.close()

# histogram of pulses needed
for i in range(len(devices)):
    plt.hist(all_pulses[i], bins=range(0, max_pulses + 2, 2), alpha=0.5, label=devices[i][0])
plt.xlabel("Pulses needed")
plt.ylabel("No. of cells")
plt.legend()
plt.savefig("programming_pulses_hist.png", dpi=150)
plt.show()
plt.close()


# Fourth test, crossbar calculation I = G^T V
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

# weight -> pair of target conductances, positive weight goes on G_plus, negative on G_minus
# other cell of pair stays at G_min, max|W| over whole matrix so every weight uses same scale
def weights_to_G(W, G_min, G_max):
    W_max = np.max(np.abs(W))
    G_plus = G_min + (G_max - G_min) * np.maximum(W, 0) / W_max
    G_minus = G_min + (G_max - G_min) * np.maximum(-W, 0) / W_max
    return G_plus, G_minus

# inputs on rows, outputs read on columns, hence the transpose
# differential current, G_min parts cancel out
def crossbar_output(G_plus, G_minus, V):
    return G_plus.T @ V - G_minus.T @ V


# random signed weights and many random inputs (0 to 1, applied as x * V_read)
W_test = rng.uniform(-1, 1, (array_size, array_size))
x_test = rng.uniform(0, 1, (array_size, 200))
V_test = x_test * V_read

windows = [3, 10, 30, 100]

print("\ncrossbar output error vs memory window")
crossbar_errors = []
for name, a_set, a_reset in devices:
    device_errors = []
    for w in windows:
        G_max_w = G_min * w
        G_plus_target, G_minus_target = weights_to_G(W_test, G_min, G_max_w)
        G_plus, p1, e1 = program_array(G_plus_target, a_set, a_reset, G_min, G_max_w, tolerance, max_pulses)
        G_minus, p2, e2 = program_array(G_minus_target, a_set, a_reset, G_min, G_max_w, tolerance, max_pulses)

        # exact answer from numpy, scaled into amps the same way the crossbar is
        scale = (G_max_w - G_min) / np.max(np.abs(W_test))
        I_exact = scale * (W_test.T @ x_test) * V_read
        I_crossbar = crossbar_output(G_plus, G_minus, V_test)

        # relative error over all outputs
        error = np.linalg.norm(I_crossbar - I_exact) / np.linalg.norm(I_exact) * 100
        device_errors.append(error)
        print(f"{name}, window {w}: {error:.2f} %")
    crossbar_errors.append(device_errors)

for i in range(len(devices)):
    plt.plot(windows, crossbar_errors[i], marker="o", label=devices[i][0])
plt.xscale("log")
plt.xticks(windows, windows)
plt.xlabel("Memory window G_max/G_min")
plt.ylabel("Crossbar output error (%)")
plt.legend()
plt.savefig("crossbar_error_vs_window.png", dpi=150)
plt.show()
plt.close()


# Fifth test, digit recognition
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

# installs scikit-learn into this python if missing (e.g. when running in IDLE)
try:
    import sklearn
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn"])

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# 1797 images, each 8x8 flattened to 64 pixels, values 0-16
X, y = load_digits(return_X_y=True)

# pixels to 0-1 so a feature of 1 maps to V_read, same as the bias row
X = X / 16

# 80/20 split, fixed seed
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# software model, one scorecard (64 weights + bias) per digit
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
software_accuracy = model.score(X_test, y_test)
print(f"\nsoftware accuracy: {software_accuracy*100:.2f} %")

# sklearn stores weights as 10 x 64 with bias separate
# crossbar wants 65 x 10: transpose, then bias as extra row
W_digits = np.vstack([model.coef_.T, model.intercept_])

# extra input fixed at 1 for the bias row, then to voltages
X_test_bias = np.hstack([X_test, np.ones((X_test.shape[0], 1))])
V_digits = X_test_bias.T * V_read


# programs the 65 x 10 weights into the crossbar and returns test accuracy
def crossbar_accuracy(W, V, y_true, alpha_set, alpha_reset, G_min, G_max, tolerance, max_pulses):
    G_plus_target, G_minus_target = weights_to_G(W, G_min, G_max)
    G_plus, p1, e1 = program_array(G_plus_target, alpha_set, alpha_reset, G_min, G_max, tolerance, max_pulses)
    G_minus, p2, e2 = program_array(G_minus_target, alpha_set, alpha_reset, G_min, G_max, tolerance, max_pulses)
    I = crossbar_output(G_plus, G_minus, V)
    # biggest column current wins
    prediction = np.argmax(I, axis=0)
    return np.mean(prediction == y_true)


# sanity check, perfectly set conductances (no programming) should match software exactly
G_plus_ideal, G_minus_ideal = weights_to_G(W_digits, G_min, G_max)
ideal_prediction = np.argmax(crossbar_output(G_plus_ideal, G_minus_ideal, V_digits), axis=0)
print(f"ideal crossbar accuracy: {np.mean(ideal_prediction == y_test)*100:.2f} % (should equal software)")

print("\ncrossbar accuracy vs device and memory window")
accuracy_results = []
for name, a_set, a_reset in devices:
    device_accuracy = []
    for w in windows:
        acc = crossbar_accuracy(W_digits, V_digits, y_test, a_set, a_reset,
                                G_min, G_min * w, tolerance, max_pulses)
        device_accuracy.append(acc * 100)
        print(f"{name}, window {w}: {acc*100:.2f} %")
    accuracy_results.append(device_accuracy)

for i in range(len(devices)):
    plt.plot(windows, accuracy_results[i], marker="o", label=devices[i][0])
plt.axhline(software_accuracy * 100, linestyle="--", color="grey", label="software")
plt.xscale("log")
plt.xticks(windows, windows)
plt.xlabel("Memory window G_max/G_min")
plt.ylabel("Test accuracy (%)")
plt.legend()
plt.savefig("accuracy_vs_window.png", dpi=150)
plt.show()
plt.close()
