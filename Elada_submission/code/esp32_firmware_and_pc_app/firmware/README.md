# Firmware ESP32-S3 — ESP32_Litter_Detection

Projet **PlatformIO**. Le fichier `platformio.ini` se trouve à la racine du projet (un niveau
au-dessus de ce dossier) : ouvre le dossier `ESP32_Litter_Detection` entier dans VS Code avec
l'extension PlatformIO IDE, puis *Build* (✓) et *Upload* (→) dans la barre d'état.
Procédure complète : README principal, §3 à §9.

## Prérequis

* VS Code + extension **PlatformIO IDE** (PlatformIO Core 6.2 ou plus).
* Tout le reste est téléchargé automatiquement d'après `platformio.ini` :
  plateforme **pioarduino 55.03.313** (core Arduino ESP32 **3.3.13**, qui contient
  esp-tflite-micro 1.4.3 + ESP-NN) et bibliothèque **JPEGDEC** (`~1.8.4`).
* Environnement à choisir selon la prise USB-C branchée :
  `esp32s3-com` (prise COM/UART, par défaut) ou `esp32s3-usb` (prise USB native).
  Carte `esp32-s3-devkitc1-n16r8` : flash 16 Mo QIO, PSRAM octale 8 Mo, Core Debug Level None.

## Organisation (convention PlatformIO)

| Fichier | Rôle |
|---|---|
| `src/main.cpp` | `setup()`/`loop()`, couche matérielle (Serial, `heap_caps`, `esp_timer`), allocation de l'arena (ancien `.ino`) |
| `src/model_data.cpp` | ton modèle, octets identiques à `models/model_int8.tflite` (`tools/verify_model_data.py`) |
| `include/device_app.h` | machine d'états du protocole et chaîne complète : réception → validation → décodage + redimension → quantification → inférence → FOMO → RESULT |
| `include/serial_protocol.h` | format des trames, CRC-32 (identique à `zlib.crc32`), analyseur octet par octet |
| `include/jpeg_decoder.h` | lecture des marqueurs JPEG avant décodage, choix de la réduction DCT, décodage JPEGDEC en flux |
| `include/image_preprocessing.h` | redimension identique à PIL `BILINEAR` (au bit près) et quantification INT8 par table |
| `include/fomo_detection.h` | déquantification, seuil, cellules, régions approximatives (8-voisins), coordonnées dans le JPG |
| `include/inference_engine.h` | TFLite Micro : `AllocateTensors`, contrôle des formes, types et quantification |
| `include/app_config.h` | **tous les réglages** (débit, taille de bloc, délais, taille max du JPG, seuil, arena, réduction DCT) |
| `include/model_data.h`, `include/model_config.h` | ta configuration du modèle, non modifiée |

`lib/` (bibliothèques privées) et `test/` (tests unitaires PlatformIO) ne sont pas utilisés :
les tests du firmware tournent sur PC avec pytest (`tests/`, à la racine du projet).

Seuls `src/main.cpp` et le code sous `#if defined(ARDUINO)` dépendent de l'ESP32. Le reste est du
C++ portable, compilé et testé sur PC (`tests/test_firmware_host.py`).

## Changer un réglage

* Dans `include/app_config.h`, ou sans toucher au code avec `build_flags` dans `platformio.ini` :

  ```ini
  build_flags =
      ${env.build_flags}
      -DARDUINO_USB_CDC_ON_BOOT=0
      -DAPP_TENSOR_ARENA_SIZE=131072
  ```

## Points importants

* **Ne rien écrire en texte sur `Serial`** : le port transporte le protocole binaire. Les messages
  passent par des trames `LOG`, affichées dans le journal de l'application PC. Pour la même
  raison, le moniteur série de PlatformIO n'affiche que des octets binaires, et il doit être
  fermé avant de lancer l'application PC.
* Quantification de l'entrée : paramètres lus dans le modèle (`scale = 1.0`, `zero_point = -128`
  pour ton modèle), donc `q = pixel − 128`. Pas de normalisation en [0,1].
* Mémoire : JPEG reçu et tampons de redimension en PSRAM, libérés après chaque image ; arena de
  160 Ko en RAM interne si possible (le modèle en utilise environ 50 Ko).
* Les longs décodages appellent `vTaskDelay(1)` toutes les 50 ms : l'USB et le chien de garde
  continuent de fonctionner.
* Protocole : `docs/PROTOCOL.md`.
