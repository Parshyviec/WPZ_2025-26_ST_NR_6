# System rozpoznawania pojazdów ze zdjęć

Program rozpoznaje na zdjęciu typ pojazdu: **autobus, samochód osobowy, motocykl lub ciężarówkę**. Zawiera skrypty do przygotowania danych i treningu sieci neuronowych (własna CNN, ResNet18, MobileNetV3) oraz aplikację okienkową, która pokazuje wynik i mapę uwagi Grad-CAM.

Danych ani wytrenowanych modeli nie ma w repozytorium, więc przed pierwszym uruchomieniem aplikacji trzeba wykonać kroki 1–5.

## Wymagania

- Python 3.10 lub nowszy
- Git
- ok. 3 GB wolnego miejsca (głównie biblioteka PyTorch)
- karta graficzna nie jest potrzebna, trening działa na procesorze

## 1. Pobierz projekt

```
git clone https://github.com/Parshyviec/rozpoznawanie_pojazdow.git
cd rozpoznawanie_pojazdow
```

## 2. Utwórz środowisko wirtualne

Windows:
```
python -m venv .venv
.venv\Scripts\activate
```

Linux / macOS:
```
python3 -m venv .venv
source .venv/bin/activate
```

Po aktywacji na początku linii w terminalu pojawi się `(.venv)`.

W PyCharmie wystarczy otworzyć folder projektu i w **File -> Settings -> Project -> Python Interpreter** wybrać **Add Interpreter -> Add Local Interpreter -> Virtualenv**.

## 3. Zainstaluj biblioteki

```
pip install torch torchvision numpy pillow matplotlib scikit-learn
```

Z kartą NVIDIA trening będzie dużo szybszy po instalacji PyTorcha z obsługą CUDA, np.:
```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

## 4. Przygotuj dane

Zdjęcia pochodzą z publicznego zbioru [helloasma/vehicle-detection-project](https://github.com/helloasma/vehicle-detection-project). Skrypt `prepare_dataset.py` wycina z niego pojedyncze pojazdy i układa je w folderze `dane`:

```
git clone --depth 1 https://github.com/helloasma/vehicle-detection-project.git zbior_yolo
python prepare_dataset.py zbior_yolo dane
```

Po tym kroku powinien istnieć folder `dane` z podfolderami `train`, `val` i `test` (razem 1031 zdjęć w 4 klasach). Folder `zbior_yolo` można potem usunąć.

## 5. Wytrenuj model

Aplikacja potrzebuje wytrenowanego modelu w pliku `.pt`. Najszybszy i najlepszy jest MobileNetV3 (kilka minut na procesorze):

```
python train.py --data dane --model mobilenet_v3 --pretrained --epochs 15 --lr 5e-4 --workers 0 --out models/best.pt
```

Przy pierwszym uruchomieniu skrypt pobierze z internetu wagi ImageNet. Na końcu wypisze wyniki na zbiorze testowym i pokaże wykresy. Program kończy się po zamknięciu okien z wykresami. Żeby ich nie wyświetlać, dodaj `--no-plot`.

Pozostałe modele (opcjonalnie):
```
python train.py --data dane --model resnet18 --pretrained --epochs 12 --lr 5e-4 --workers 0 --out models/resnet18.pt
python train.py --data dane --model cnn --epochs 40 --img-size 160 --lr 2e-3 --balance --patience 10 --workers 0 --out models/cnn.pt
```

## 6. Uruchom aplikację

```
python gui.py
```

Aplikacja sama wczytuje model `models/best.pt`. Inny model wskażesz parametrem, np. `python gui.py --model models/resnet18.pt`, albo przyciskiem **Wczytaj model…** w oknie. Potem kliknij **Wczytaj zdjęcie…** i wybierz zdjęcie pojazdu.

## Pozostałe skrypty

| Skrypt | Do czego służy | Przykład |
| --- | --- | --- |
| `analyze_data.py` | statystyki i wykresy zbioru danych | `python analyze_data.py --data dane` |
| `evaluate.py` | ocena i porównanie modeli na zbiorze testowym | `python evaluate.py --data dane --checkpoints models/best.pt models/cnn.pt --workers 0` |
| `predict.py` | rozpoznanie zdjęć z wiersza poleceń | `python predict.py zdjecie.jpg --model models/best.pt` |

Opis parametrów każdego skryptu: `python <skrypt>.py --help`.

