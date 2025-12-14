from PIL import Image
import numpy as np
import os

FORCE_RETRAIN = False


# SAVE / LOAD WEIGHTS

def save_weights(path="weights.npz"):
    np.savez(path, W1=W1, W2=W2)
    print(">> Zapisano wagi do:", path)

def load_weights(path="weights.npz"):
    global W1, W2
    data = np.load(path)
    W1 = data["W1"]
    W2 = data["W2"]
    print(">> Wczytano istniejące wagi z:", path)


# 0. Constant

IMG_W = 28
IMG_H = 28
EPOCHS = 1000
LEARNING_RATE = 0.05
BATCH_SIZE = 8
HIDDEN_SIZE = 64

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
OUTPUT_SIZE = len(LETTERS)
CLASS_INDEX = {letter: i for i, letter in enumerate(LETTERS)}


# Functions


def sigmoid(x):
    # Zabezpieczenie numeryczne
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(a):
    return a * (1 - a)

# Image -> vector

def image_to_vector(path, size=(IMG_H, IMG_W)):
    img = Image.open(path).convert("L")
    img = img.resize(size, Image.NEAREST)
    arr = np.array(img)
    arr = (arr < 128).astype(float)
    return arr.flatten()


# Load dataset

def load_dataset(base_dir="learning_dataset"):
    X = []
    Y = []
    if not os.path.exists(base_dir):
        print(f"Błąd: Katalog '{base_dir}' nie istnieje!")
        return np.array([]), np.array([])
        
    for letter in LETTERS:
        if letter.isupper():
            dirs = [os.path.join(base_dir, letter)]
        else:
            dirs = [os.path.join(base_dir, letter + "1")]
        
        dirs = [d for d in dirs if os.path.isdir(d)]
        for d in dirs:
            for file in os.listdir(d):
                if file.lower().endswith((".png", ".jpg", ".bmp", ".jpeg")):
                    path = os.path.join(d, file)
                    X.append(image_to_vector(path))
                    onehot = np.zeros(OUTPUT_SIZE)
                    onehot[CLASS_INDEX[letter]] = 1
                    Y.append(onehot)
    return np.array(X, dtype=float), np.array(Y, dtype=float)

print("Wczytywanie datasetu…")
X, Y = load_dataset()
if len(X) == 0:
    exit()
n_samples = X.shape[0]
print("Gotowe! Załadowano:", n_samples, "obrazów")

input_size = X.shape[1]
weights_file = "weights.npz"

if os.path.exists(weights_file) and not FORCE_RETRAIN:
    load_weights(weights_file)
else:
    print("Inicjalizacja losowych wag...")
    rng = np.random.RandomState(42)
    W1 = rng.randn(input_size, HIDDEN_SIZE) * 0.1
    W2 = rng.randn(HIDDEN_SIZE, OUTPUT_SIZE) * 0.1


def iterate_minibatches(X, Y, batch_size=None):
    N = X.shape[0]
    indices = np.arange(N)
    np.random.shuffle(indices)
    for start in range(0, N, batch_size):
        batch_idx = indices[start:start+batch_size]
        yield X[batch_idx], Y[batch_idx]


def train_network():
    global W1, W2
    print("Rozpoczynam trening (Zgodnie z Rys. 6)...")
    
    for epoch in range(EPOCHS):
        epoch_error = 0.0
        batches = 0
        
        for xb, yb in iterate_minibatches(X, Y, BATCH_SIZE):
            N = xb.shape[0] # Wielkość batcha

            # PROPAGACJA WPRZÓD
            
            z1 = np.dot(xb, W1)       
            a1 = sigmoid(z1)          # Warstwa ukryta
            
            z2 = np.dot(a1, W2)       
            a2 = sigmoid(z2)          # Warstwa wyjsciowa


            loss = np.mean((yb - a2) ** 2)
            epoch_error += loss
            batches += 1
            
            # PROPAGACJA WSTECZ
            
            error_diff = (yb - a2)    # (C - u)
            deriv_out = sigmoid_derivative(a2) # f'(S_i)
            
            delta2 = error_diff * deriv_out  # delta_i
            
            # DELTA
            
            weighted_error_hidden = np.dot(delta2, W2.T) 
            deriv_hidden = sigmoid_derivative(a1) # f'(S_m)
            
            delta1 = weighted_error_hidden * deriv_hidden

            #AKTUALIZACJA WAG
            
            adjustment_W2 = np.dot(a1.T, delta2) / N
            adjustment_W1 = np.dot(xb.T, delta1) / N
            
            W2 = W2 + (LEARNING_RATE * adjustment_W2)
            W1 = W1 + (LEARNING_RATE * adjustment_W1)

        epoch_error /= max(1, batches)
        if (epoch + 1) % 100 == 0 or epoch == 0:
            print(f"Epoka {epoch+1}/{EPOCHS}, Błąd średniokwadratowy: {epoch_error:.6f}")

    print("Trening zakończony!")
    save_weights("weights.npz")


# Testing Function

def test_image(path, topk=1, only_detected=False):
    x = image_to_vector(path).reshape(1, -1)

    z1 = np.dot(x, W1)
    a1 = sigmoid(z1)
    z2 = np.dot(a1, W2)
    a2 = sigmoid(z2)[0] 
    
    idxs = np.argsort(a2)[::-1][:topk]

    if(only_detected):
        if f"{LETTERS[idxs[0]]}" in path:
            return True
        else:
            return False
    else:
        return LETTERS[idxs[0]], a2[idxs[0]]


# Test execution

def multiply_test(base_dir="test_dataset"):
    good = 0
    bad = 0
    if not os.path.exists(base_dir):
        return 0, 0
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file.lower().endswith((".png", ".jpg", ".jpeg")):
                path = os.path.join(root, file)
                if test_image(path, only_detected=True):
                    good += 1
                else:
                    bad += 1
    return good, bad

if FORCE_RETRAIN:
    train_network()

good, bad = multiply_test()
total = good + bad
if total > 0:
    print(f"Wynik testu: {good}/{total} poprawnych ({good/total*100:.1f}%)")