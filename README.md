# Rozpoznawanie cyfr

Projekt ten to system klasyfikacji wzorców oparty na 10 niezależnych perceptronach.Pozwala on na własnoręczne wyklikanie cyfry na matrycy i sprawdzenie w czasie rzeczywistym jaki został narysowany kształt czyli cyfra.

## Główne cechy
1. **Interaktywne GUI**: Płótno o rozmiarze 5x7 kratek do rysowania i testowania modelu w czasie rzeczywistym.
2. **Algorytm PLA**: Algorytm uczenia, który przechowuje najlepszy dotychczasowy zestaw wag, zapewniając stabilność modelu
3. **Raportowanie pomyłek**: System szczegółowo wypisuje, na których plikach testowych model poległ.

![Zrzut ekranu działania programu](https://github.com/JakubDolas/Number-Guesser/blob/main/image.png)

```bash
cd Number-Guesser

# Zainstaluj zależności
pip install -r requirements.txt

# Wytrenuj model
python train.py

# Po pomyślnym trenowaniu uruchom program
python main.py
