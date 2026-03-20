import os
import json
import numpy as np

INPUT_SIZE = 35
NUM_CLASSES = 10
LEARNING_RATE = 0.1
EPOCHS = 2000

def load_data_from_dir(base_dir):
    X, y, filenames = [], [], []
    for digit in range(NUM_CLASSES):
        folder = f"{base_dir}/{digit}"
        if not os.path.exists(folder):
            continue
        for file_name in os.listdir(folder):
            if file_name.endswith(".json"):
                with open(os.path.join(folder, file_name), 'r') as f:
                    pixels = json.load(f)
                    X.append(np.array(pixels + [1.0]))
                    y.append(digit)
                    filenames.append(file_name)
    return np.array(X), np.array(y), filenames

print("Wczytywanie danych...")
X_train, y_train, _ = load_data_from_dir("dane")
X_val, y_val, val_files = load_data_from_dir("walidacja")

if len(X_train) == 0:
    print("Błąd: Folder 'dane' jest pusty")
    exit()

all_weights = {}

for digit in range(NUM_CLASSES):
    print(f"Uczenie perceptronu dla cyfry: {digit}...", end="\r")
    
    # Inicjalizacja wag
    w = np.random.uniform(-0.5, 0.5, INPUT_SIZE + 1)
    best_w = np.copy(w)
    min_errors = float('inf')
    
    for epoch in range(EPOCHS):
        errors = 0
        # Przebiegamy przykłady w losowej kolejności
        indices = np.random.permutation(len(X_train))
        
        for idx in indices:
            xi = X_train[idx]
            # Cel: 1 dla tej cyfry, -1 dla pozostałych
            target = 1.0 if y_train[idx] == digit else -1.0
            
            prediction = 1.0 if np.dot(xi, w) > 0 else -1.0
            
            # Reguła uczenia perceptronu
            if prediction != target:
                errors += 1
                w += LEARNING_RATE * target * xi
        
        # Zachowujemy wagi z najmniejszą liczbą błędów
        if errors < min_errors:
            min_errors = errors
            best_w = np.copy(w)
            
        if min_errors == 0:
            break

    all_weights[str(digit)] = best_w.tolist()

# Zapis wag
with open("weights.json", "w") as f:
    json.dump(all_weights, f)
print("\nNauka zakończona. Wagi zapisane w weights.json.")

if len(X_val) > 0:
    print("\n--- RAPORT BŁĘDÓW NA ZBIORZE WALIDACYJNYM ---")
    correct = 0
    
    for i in range(len(X_val)):
        xi = X_val[i]
        true_label = y_val[i]
        fname = val_files[i]
        
        # Sprawdzamy wyniki wszystkich perceptronów
        scores = {d: np.dot(xi, np.array(all_weights[str(d)])) for d in range(NUM_CLASSES) if str(d) in all_weights}
        
        # Wybieramy te, które "odpaliły" (wynik > 0)
        active = [d for d, s in scores.items() if s > 0]
        active.sort(key=lambda d: scores[d], reverse=True)

        if not active:
            print(f"[BŁĄD: BRAK REAKCJI] Plik: {fname} | Prawda: {true_label}")
        else:
            prediction = active[0]
            if prediction == true_label:
                correct += 1
            else:
                print(f"[BŁĄD: POMYŁKA] Plik: {fname} | Prawda: {true_label} | Model uznał: {prediction} (Wykryto też: {active})")

    print(f"\n--- PODSUMOWANIE WALIDACJI ---")
    print(f"Skuteczność: {(correct/len(X_val))*100:.2f}% ({correct}/{len(X_val)})")
else:
    print("\nBrak danych w folderze 'walidacja' – nie wykonano raportu pomyłek.")