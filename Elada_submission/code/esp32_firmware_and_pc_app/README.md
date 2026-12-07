# ESP32 AI Litter Detection

Détection de déchets dans des photos JPG avec ton modèle FOMO INT8, **entièrement exécuté sur
l'ESP32-S3 N16R8**. Le PC Windows sert seulement d'interface : il choisit l'image, l'envoie
par USB, puis affiche le résultat renvoyé par la carte.

```
 Windows 10 (PySide6)                          ESP32-S3 N16R8 (Arduino)
 ┌──────────────────────┐   USB série, trames   ┌─────────────────────────────────────────┐
 │ choisir JPG, aperçu  │  START/DATA/END+CRC   │ réception (PSRAM) → validation JPEG     │
 │ DETECT ──────────────┼──────────────────────►│ décodage JPEGDEC → redimension PIL exact │
 │                      │                       │ quantification INT8 → TFLite Micro      │
 │ image annotée,       │◄──────────────────────┤ grille FOMO → cellules + régions        │
 │ tableaux, temps      │  RESULT / DONE/ERROR  │                                         │
 └──────────────────────┘                       └─────────────────────────────────────────┘
```

> **Découverte importante sur ton modèle.** L'entrée INT8 réelle de `model_int8.tflite` a
> `scale = 1.0` et `zero_point = -128`. La couche `Rescaling(1/255)` a été fusionnée dans la
> première convolution lors de la conversion. Le modèle attend donc les **pixels bruts 0–255**
> et la quantification correcte est simplement `q = pixel − 128`. Si l'on normalisait d'abord
> en [0,1] puis quantifiait, tous les pixels vaudraient −128 ou −127 et les sorties seraient
> fausses (écart moyen de 0,67 en probabilité, mesuré). Le firmware lit ces paramètres dans le
> modèle au démarrage au lieu de les supposer.

---

## Contenu du projet

```
ESP32_Litter_Detection/                   ← dossier à ouvrir dans VS Code (PlatformIO)
├── platformio.ini                        projet PlatformIO : carte, PSRAM, USB, bibliothèques
├── firmware/                             firmware ESP32-S3
│   ├── src/
│   │   ├── main.cpp                      setup/loop, accès matériel (Serial, PSRAM, timer)
│   │   └── model_data.cpp                ton modèle (octets identiques au .tflite, vérifié)
│   ├── include/
│   │   ├── device_app.h                  machine d'états du protocole + chaîne de traitement
│   │   ├── serial_protocol.h             trames, CRC32, analyseur octet par octet
│   │   ├── jpeg_decoder.h                validation des marqueurs JPEG + décodage JPEGDEC en flux
│   │   ├── image_preprocessing.h         redimension identique à PIL BILINEAR + quantification
│   │   ├── fomo_detection.h              seuil, cellules, régions approximatives, coordonnées
│   │   ├── inference_engine.h            TensorFlow Lite Micro (vérification des tenseurs)
│   │   ├── app_config.h                  tous les réglages (seuil, tailles, délais, arena…)
│   │   ├── model_data.h
│   │   └── model_config.h                ton fichier d'origine, non modifié
│   └── README.md
├── .vscode/extensions.json               propose d'installer l'extension PlatformIO IDE
├── pc_app/                               application Windows
│   ├── main.py, gui.py                   fenêtre PySide6
│   ├── serial_client.py                  ports COM, session série, thread de travail
│   ├── protocol.py                       protocole (identique au firmware)
│   ├── image_visualization.py            vérification JPG, dessin des résultats, sauvegarde
│   └── requirements.txt
├── models/                               fichiers d'origine en lecture seule
│   ├── model.keras, model_int8.tflite
│   ├── original_firmware_export/         tes model_data.cpp/.h et model_config.h d'origine
│   └── model_report.json                 rapport généré par tools/inspect_model.py
├── tools/
│   ├── inspect_model.py                  formes, quantification, opérateurs, ops enregistrées
│   ├── verify_model_data.py              model_data.cpp == model_int8.tflite (et --fix)
│   ├── compare_with_reference.py         validation ESP32 vs référence PC (tests uniquement)
│   └── device_cli.py                     client en ligne de commande pour les tests matériels
├── docs/PROTOCOL.md                      spécification du protocole série
├── tests/                                tests automatisés (pytest + firmware compilé sur PC)
├── INSTALL_WINDOWS.bat, RUN_WINDOWS.bat
└── README.md
```

---

## 1. Logiciels nécessaires

| Logiciel | Version | Rôle |
|---|---|---|
| Windows 10 64 bits | 21H2 ou plus récent | |
| Python | 3.10 ou plus récent, 64 bits ([python.org](https://www.python.org/downloads/windows/)) | application PC |
| Visual Studio Code | récent ([code.visualstudio.com](https://code.visualstudio.com/)) | éditeur |
| Extension **PlatformIO IDE** pour VS Code | récente, avec **PlatformIO Core 6.2 ou plus** | compiler et téléverser le firmware |
| Câble USB-C **de données** | | un câble « charge seule » ne fait pas apparaître de port COM |

Le reste est téléchargé **automatiquement** par PlatformIO à la première compilation, d'après
`platformio.ini` : la chaîne de compilation Xtensa, le core Arduino ESP32 3.3.13 (qui contient
TensorFlow Lite Micro) et la bibliothèque JPEGDEC. Arduino IDE n'est plus nécessaire, et rien
n'est à installer à la main dans un gestionnaire de cartes ou de bibliothèques.

## 2. Installation sur Windows 10

1. Installe Python depuis python.org et coche **« Add python.exe to PATH »**.
2. Double-clique sur **`INSTALL_WINDOWS.bat`**. Il crée un environnement `.venv` et installe
   PySide6, pyserial et Pillow. Aucun TensorFlow n'est nécessaire pour l'application.
3. Les pilotes : les ports USB natifs de l'ESP32-S3 fonctionnent sans pilote sous Windows 10.
   Si ta carte passe par un convertisseur CH340/CH343, installe le pilote WCH (CH343SER) ;
   pour un CP210x, le pilote Silicon Labs.

Commandes équivalentes (dans `cmd`, depuis le dossier du projet) :

```bat
py -3 -m venv .venv
.venv\Scripts\python -m pip install -r pc_app\requirements.txt
```

## 3. Ouvrir le projet dans VS Code (PlatformIO)

1. **Place le projet dans un chemin court, sans accents ni espaces**, par exemple
   `C:\esp\ESP32_Litter_Detection`. Sous Windows, la compilation ESP32 crée des chemins très
   longs : un dossier profond (Bureau, OneDrive, Téléchargements…) peut provoquer des erreurs
   « No such file or directory » qui n'ont rien à voir avec le code.
2. Dans VS Code, ouvre *Extensions* (`Ctrl+Maj+X`), cherche **PlatformIO IDE** et installe-la.
   La première installation de PlatformIO Core prend quelques minutes ; redémarre VS Code quand
   c'est demandé. (En ouvrant le projet, VS Code peut aussi proposer l'extension tout seul grâce
   à `.vscode/extensions.json`.)
3. *Fichier → Ouvrir le dossier…* et choisis le dossier **`ESP32_Litter_Detection`**, celui qui
   contient `platformio.ini`. Autre chemin : icône PlatformIO (la tête de fourmi) →
   *PIO Home → Open Project*.
4. Choisis l'environnement qui correspond à la prise USB-C de la carte (voir §7) : dans la barre
   d'état en bas, clique sur le sélecteur d'environnement (`Default (ESP32_Litter_Detection)`)
   et choisis `env:esp32s3-com` ou `env:esp32s3-usb`. « Default » correspond à `esp32s3-com`.
5. Clique sur **✓ (Build)** dans la barre d'état. La **première compilation** télécharge la
   plateforme, la chaîne de compilation et le core ESP32 : plusieurs centaines de Mo à
   télécharger, environ 3 Go sur le disque, 5 à 15 minutes selon la connexion. Ensuite, une
   compilation prend environ 20 secondes. Résultat attendu : `[SUCCESS]`, avec environ 15 % de
   la flash et 19 % de la RAM statique utilisées.

Si une version trop ancienne de PlatformIO Core est signalée : ouvre le terminal PlatformIO
(icône `>_` dans la barre d'état) et tape `pio upgrade`, puis redémarre VS Code.

Les anciennes bibliothèques TFLite que tu as pu installer dans Arduino IDE
(« TensorFlowLite_ESP32 », « Chirale_TensorFlowLite », « EloquentTinyML ») ne gênent plus :
PlatformIO ne prend que les bibliothèques déclarées dans `platformio.ini`.

## 4. Plateforme et core ESP32 (figés dans `platformio.ini`)

`platform = …/55.03.313/platform-espressif32.zip` : plateforme **pioarduino 55.03.313**, qui
fournit le **core Arduino ESP32 3.3.13** (ESP-IDF 5.5). Ce core embarque, déjà compilées,
**esp-tflite-micro 1.4.3** (TensorFlow Lite Micro d'Espressif) et **ESP-NN 1.5.0** (noyaux
optimisés pour l'ESP32-S3). Le firmware les utilise directement avec
`#include "tensorflow/lite/micro/..."` : aucune bibliothèque TFLite à ajouter.

La version est figée exprès. Un autre core peut déplacer des en-têtes : c'est déjà arrivé, car
esp-tflite-micro 1.4 a déplacé `schema_generated.h` de `tensorflow/lite/schema/` vers
`tensorflow/lite/micro/schema/`. Le firmware accepte maintenant les deux emplacements. Si tu
changes la ligne `platform`, recompile et vérifie le résultat avant de flasher.

## 5. Bibliothèques et versions

| Composant | Version | Fourni par |
|---|---|---|
| esp-tflite-micro (TFLite Micro) + ESP-NN | 1.4.3 + 1.5.0 | core 3.3.13, automatique |
| JPEGDEC (Larry Bank) | 1.8.4 ou 1.8.x plus récente (`~1.8.4`) | `lib_deps` dans `platformio.ini`, automatique |
| PySide6 / pyserial / Pillow | ≥ 6.6 / ≥ 3.5 / ≥ 10.1 | `pc_app/requirements.txt` |
| tensorflow, tflite-micro, numpy, pytest | facultatif | `requirements-dev.txt` (outils et tests seulement) |

## 6. Réglages de la carte (dans `platformio.ini`)

Les réglages du menu *Outils* d'Arduino IDE sont écrits une fois pour toutes dans
`platformio.ini` et appliqués à chaque compilation :

| Réglage Arduino IDE | Valeur | Équivalent PlatformIO |
|---|---|---|
| Carte | ESP32S3 Dev Module | `board = esp32-s3-devkitc1-n16r8` |
| Flash Size / Flash Mode | 16MB / QIO 80MHz | compris dans la définition de la carte |
| PSRAM | OPI PSRAM (le « R8 » de N16R8 est une PSRAM octale) | compris (`memory_type = qio_opi`, `BOARD_HAS_PSRAM`) |
| CPU Frequency | 240MHz | compris |
| Arduino Runs On / Events Run On | Core 1 / Core 1 | compris |
| Partition Scheme | 16M Flash (3MB APP/9.9MB FATFS) | `board_build.partitions = app3M_fat9M_16MB.csv` |
| Core Debug Level | **None** (le port série transporte le protocole binaire) | `-DCORE_DEBUG_LEVEL=0` |
| USB Mode | Hardware CDC and JTAG | `-DARDUINO_USB_MODE=1` |
| USB CDC On Boot | selon la prise utilisée (§7) | choix de l'environnement |
| Upload Speed | 921600 | `upload_speed = 921600` |

## 7. Choisir l'environnement selon la prise USB

Les cartes N16R8 n'ont pas toutes le même câblage USB. Beaucoup ont **deux prises USB-C** :

| Prise utilisée | Environnement PlatformIO | Équivaut à « USB CDC On Boot » | Ce que voit Windows | Débit |
|---|---|---|---|---|
| **COM / UART** (puce CH340/CH343 ou CP2102) | **`esp32s3-com`** (par défaut) | Disabled | « USB-SERIAL CH340 » / « CP210x » | limité par le débit (921600 conseillé) |
| **USB** (natif, GPIO19/20 de l'ESP32-S3) | **`esp32s3-usb`** | Enabled | « Périphérique série USB », VID 303A | rapide ; le débit choisi dans l'app est ignoré |

Le firmware utilise `Serial` dans les deux cas. Il faut simplement que l'environnement
corresponde à la prise branchée : le mauvais environnement compile et se téléverse sans erreur,
mais l'application PC n'obtient ensuite aucune réponse.

Pour que la prise USB native devienne le choix par défaut, remplace
`default_envs = esp32s3-com` par `default_envs = esp32s3-usb` dans `platformio.ini`.

## 8. Téléversement (flash)

1. Branche la carte.
2. Clique sur **→ (Upload)** dans la barre d'état (ou panneau PlatformIO → *PROJECT TASKS* →
   `esp32s3-com` ou `esp32s3-usb` → *General* → *Upload*). PlatformIO compile si besoin et trouve
   le port tout seul. S'il choisit le mauvais port, ajoute la ligne `upload_port = COM5` (avec ton
   numéro de port) dans la section `[env:...]` utilisée de `platformio.ini`.
3. Si le téléversement n'arrive pas à se connecter : maintiens **BOOT**, appuie puis relâche
   **RST**, relâche **BOOT**, puis relance *Upload*. Ensuite, appuie sur **RST**.
4. **Ferme le moniteur série de PlatformIO** (icône prise 🔌 de la barre d'état, ou le terminal
   « Monitor » dans VS Code) avant de lancer l'application PC : un seul programme peut ouvrir le
   port COM. Le moniteur n'affiche de toute façon que des octets binaires : c'est normal.

## 9. Identifier le port COM

* *Gestionnaire de périphériques → Ports (COM et LPT)*. Débranche et rebranche la carte pour
  voir quel port apparaît. Dans VS Code : *PIO Home → Devices* liste aussi les ports.
* L'application liste en premier les adaptateurs reconnus : Espressif natif (VID 303A),
  WCH CH34x (1A86), Silicon Labs CP210x (10C4), FTDI (0403).
* Après un téléversement en USB natif, le numéro du port peut changer : clique sur **Refresh ports**.

## 10. Lancer l'application Windows

Double-clique sur **`RUN_WINDOWS.bat`**. Équivalent : `.venv\Scripts\python pc_app\main.py`.

1. Choisis le port COM et le débit (921600 par défaut), puis clique sur **Connect**.
2. L'indicateur devient vert et affiche « Connected — model ready ». Le panneau montre ce que
   la carte rapporte : version du firmware, forme du modèle, paramètres de quantification lus
   dans le modèle, arena utilisée, PSRAM libre.

Journal de l'application : `%LOCALAPPDATA%\ESP32LitterDetection\pc_app.log`.

## 11. Sélectionner un JPG

**Select JPG…** accepte `.jpg` et `.jpeg`. L'application vérifie le fichier avant l'envoi :
signature JPEG, décodage complet (fichier tronqué ou corrompu), taille maximale annoncée par
l'ESP32, type de JPEG. Les JPEG **progressifs** ou **CMYK** ne sont pas lisibles correctement
par le décodeur de l'ESP32. Si la case correspondante est cochée (par défaut), ils sont
réencodés en JPEG baseline (qualité 95) avant l'envoi, et un avertissement l'indique.

L'orientation EXIF est ignorée, exactement comme dans ton script d'entraînement
(`Image.open` sans `exif_transpose`) : l'image est traitée et affichée telle qu'elle est stockée.

## 12. Lancer la détection

Clique sur **DETECT**. La barre de progression suit l'envoi par blocs, puis les étapes que
l'ESP32 renvoie (validation, décodage + redimension, quantification, inférence,
post-traitement). Le résultat affiche :

* l'image d'origine (proportions conservées) avec les **cellules** détectées en rouge et leur
  probabilité, et les **régions approximatives** en jaune ;
* le nombre de cellules, la confiance maximale, le seuil utilisé, le **temps d'inférence
  mesuré sur l'ESP32**, le temps de décodage, le temps total, la durée du transfert USB ;
* les tableaux des cellules (coordonnées dans la grille, probabilités litter/background,
  centre et zone en pixels du JPG) et des régions ;
* l'onglet **Model input (ESP32)** : l'image 96×96 exacte que l'ESP32 a donnée au modèle,
  renvoyée par la carte. C'est utile pour vérifier le prétraitement.

Le **seuil** (0,05–0,99) est appliqué par l'ESP32 : après l'avoir changé, relance DETECT. Les
cases d'affichage (cellules, régions, étiquettes, carte de chaleur, grille) se mettent à jour
sans nouvelle inférence. **Clear / reset** efface tout ; pendant un traitement, le même bouton
devient **Cancel** et interrompt le transfert.

**À propos des régions.** La sortie FOMO est une grille de 12×12 cellules, chacune couvrant
8×8 pixels de l'entrée du modèle. Ce ne sont pas des boîtes englobantes. Les régions jaunes
regroupent seulement des cellules positives adjacentes : elles sont **approximatives** et ne
sont pas prédites par le modèle. Leur précision est celle de la grille.

![Interface (capture réalisée avec le firmware de test PC : détections du substitut sans IA)](docs/gui_screenshot_pc_stub.png)

*Capture de l'interface prise avec le firmware compilé sur PC et son substitut sans IA : les
cellules affichées ne viennent pas du modèle. Avec la carte, le statut indique « OK (TFLite Micro…) ».*

## 13. Enregistrer l'image annotée

**Save annotated image…** enregistre en PNG ou JPG, en pleine résolution, avec une bande de
légende ajoutée sous l'image : l'image elle-même garde sa taille et ses proportions, et la légende
ne masque aucune détection.

## 14. Dépannage

| Symptôme | Cause probable et solution |
|---|---|
| Compilation : `tensorflow/lite/micro/micro_interpreter.h: No such file` | La ligne `platform` de `platformio.ini` a été changée pour un core 2.x (sans TFLite Micro) : remets la ligne pioarduino 55.03.313 d'origine. |
| Compilation : définitions multiples ou erreurs dans `tensorflow/...` | Une bibliothèque TFLite a été ajoutée dans `lib_deps` ou dans `firmware/lib` : retire-la, le core fournit déjà TFLite Micro. |
| Compilation : `JPEGDEC.h: No such file` | Le téléchargement de JPEGDEC a échoué : vérifie la connexion, supprime le dossier `.pio` du projet et relance *Build*. |
| Première compilation bloquée sur « Installing… » ou erreur de téléchargement | PlatformIO doit joindre github.com (plateforme, core, outils) et registry.platformio.org (JPEGDEC). Réseau d'école ou d'entreprise filtré : essaie un autre réseau (partage de connexion du téléphone). |
| Erreurs « No such file or directory » sur des fichiers du core, avec un chemin très long | Chemin du projet trop long ou avec accents : déplace le projet vers `C:\esp\ESP32_Litter_Detection` (§3), supprime `.pio` et recompile. |
| Upload : « Failed to connect to ESP32-S3 » ou « No serial data received » | Procédure BOOT/RST (§8) ; mauvais port : ajoute `upload_port = COMx` ; moniteur série encore ouvert. |
| « No answer from the ESP32 » | Mauvais port ; moniteur série encore ouvert ; environnement `esp32s3-com`/`esp32s3-usb` qui ne correspond pas à la prise (§7) ; firmware non téléversé ; en UART, débit différent de 921600. |
| « already in use » / « Access is denied » | Un autre programme (moniteur série Arduino) utilise le port. |
| Statut « MODEL NOT READY » | Le texte d'état explique la cause : arena trop petite, opération manquante, PSRAM absente. |
| ERROR NO_MEMORY | PSRAM non détectée (la ligne `board` de `platformio.ini` doit rester `esp32-s3-devkitc1-n16r8`), ou image énorme décodée en pleine résolution. |
| ERROR TIMEOUT / retransmissions | Câble de mauvaise qualité ou débit trop élevé sur la prise UART : essaie 460800. |
| ERROR UNSUPPORTED_JPEG | JPEG arithmétique, 12 bits, sans perte ou CMYK : laisse la conversion en baseline activée. |
| « The ESP32 restarted while processing » | Plantage ou baisse de tension : regarde le journal (les messages de démarrage de l'ESP32 y sont recopiés), essaie un autre port USB ou câble. |
| La carte n'apparaît pas du tout | Câble de charge seule ; pilote CH343/CP210x manquant ; essaie l'autre prise USB-C. |

## 15. Tensor arena et PSRAM

* **Arena TFLite Micro** : `APP_TENSOR_ARENA_SIZE` dans `firmware/include/app_config.h`, **160 Ko** par défaut.
  Le minimum mesuré pour ce modèle avec TFLite Micro est d'environ **50 Ko** (noyaux de
  référence sur PC, `tests/test_model.py`). La marge couvre les tampons de travail d'ESP-NN.
  L'arena est placée en **RAM interne** (plus rapide) si possible, sinon en PSRAM.
  `MODEL_ARENA_SIZE` (512 Ko) dans ton `model_config.h` n'est plus utilisé, mais le fichier
  reste inchangé. L'application affiche la taille réellement utilisée (« Arena x/160 KB ») :
  tu peux réduire la valeur si tu manques de RAM.
* **PSRAM (8 Mo)** : elle reçoit le JPEG (jusqu'à 4 Mo, `APP_MAX_JPEG_BYTES`) ainsi que les
  tables et accumulateurs du redimensionnement. La taille annoncée par le PC est vérifiée
  **avant** toute allocation. Toutes les zones temporaires sont libérées après chaque image ;
  seul le tampon d'entrée du modèle (27 Ko) est conservé.
* Le JPEG compressé est libéré dès la fin du décodage, avant l'inférence.

## 16. Tailles d'image prises en charge et limites

| Élément | Limite (réglable dans `firmware/include/app_config.h`) |
|---|---|
| Taille du fichier JPG | 1 octet à 4 Mo (`APP_MAX_JPEG_BYTES`) |
| Largeur / hauteur | 1 à 12 000 px (`APP_MAX_JPEG_DIMENSION`) |
| Types JPEG | baseline Huffman 8 bits, niveaux de gris ou YCbCr. Progressif : seulement en 1/8 (DC), donc converti par le PC |
| Réduction DCT | 1/2, 1/4 ou 1/8 tant que l'image décodée reste ≥ 4 × 96 px sur chaque côté (`APP_JPEG_MIN_DECODED_FACTOR`, 0 = toujours pleine résolution) |

Exemples de durée de décodage : une photo de 12 Mpx est décodée en 1/4 (1000×750), ce qui est
bien plus rapide qu'en pleine résolution. Le temps réel est affiché après chaque détection.

Tous les réglages `APP_...` de `app_config.h` peuvent aussi être changés sans toucher au code,
dans `build_flags` de `platformio.ini`, par exemple `-DAPP_TENSOR_ARENA_SIZE=131072`.

---

## Prétraitement : comment l'ESP32 reproduit l'entraînement

Ton script d'entraînement fait : `Image.open(path).convert("RGB").resize((96, 96), Image.Resampling.BILINEAR)`,
puis des pixels float32 de 0 à 255, puis le modèle (qui commence par `Rescaling(1/255)`).

L'ESP32 fait :

1. **Décodage JPEG** avec JPEGDEC, en flux, bloc de MCU par bloc : l'image décodée complète
   n'est jamais stockée. Les JPEG couleur sortent en RGB565 ; les JPEG en niveaux de gris sortent
   en 8 bits puis sont répliqués R=G=B, comme `convert("RGB")`.
2. **Redimensionnement** : réimplémentation exacte de `Image.resize(BILINEAR)` de Pillow, version
   8 bits. C'est un filtre triangulaire dont le support s'élargit avec le facteur de réduction
   (donc antialiasé), avec des coefficients en virgule fixe 22 bits, deux passes séparables, un
   arrondi intermédiaire en uint8 et l'ordre des passes choisi selon la même règle que Pillow.
   **À pixels décodés identiques, le résultat est identique au bit près à Pillow 13** : vérifié
   sur 36 configurations pendant le développement, dont 13 dans la suite automatisée (RGB, gris,
   RGB565, réduction, agrandissement, images très hautes ou très larges, 1×1).
   L'image est étirée en carré sans conserver les proportions, comme à l'entraînement.
3. **Quantification** avec les paramètres réels du tenseur : `q = round(pixel / 1.0) + (-128)`.
   Pas de division par 255, pas d'inversion RGB/BGR.
4. **Inférence** TFLite Micro, puis **déquantification** de la sortie : `p = (q + 128) / 256`.

Écarts qui restent par rapport à l'entraînement :

* **RGB565** : JPEGDEC sort la couleur sur 5/6/5 bits, ce qui donne une erreur de 0 à 4 niveaux
  par pixel avant la moyenne.
* **Réduction DCT** pour les grandes images : l'image est décodée en 1/2, 1/4 ou 1/8 avant le
  redimensionnement.
* **Décodeur JPEG différent** : la transformée inverse (IDCT) et le suréchantillonnage de la
  chrominance de JPEGDEC diffèrent de ceux de libjpeg-turbo, utilisé par Pillow.

Estimation hors ligne des deux premiers effets avec le vrai modèle, sur 6 scènes synthétiques de
640×480 à 4000×3000 (`tools/compare_with_reference.py --simulate`) : entrée du modèle à environ
**1,6 niveau** près en moyenne (au plus 7), probabilité « litter » à **0,043** près au maximum,
et **98,6 à 100 %** des cellules identiques au seuil de 0,5. L'effet du décodeur JPEG lui-même
ne peut se mesurer que sur la carte (voir H4 ci-dessous).

## Validation du modèle

`python tools/inspect_model.py` (TensorFlow ou le paquet `tflite` est requis) :

* entrée `[1, 96, 96, 3]` INT8, scale 1.0, zero_point −128 ; sortie `[1, 12, 12, 2]` INT8, scale 1/256, zero_point −128 ;
* 9 opérateurs, tous INT8 intégrés à TFLite Micro et accélérés par ESP-NN : `CONV_2D` ×5,
  `DEPTHWISE_CONV_2D` ×3, `SOFTMAX` ×1 ; aucun tenseur float ;
* `MODEL_REGISTER_OPS` de ton `model_config.h` enregistre ces 3 opérations, plus 5 inutilisées
  (Mul, Add, Reshape, Quantize, Dequantize), ce qui est sans danger ;
* `python tools/verify_model_data.py` confirme que `model_data.cpp` contient **exactement** les
  12 552 octets de `model_int8.tflite` (sha256 `dc286af5…a375`). Avec `--fix`, il régénère le
  fichier si ce n'est plus le cas.

## Tests

### Tests logiciels (exécutés, sans ESP32)

`python -m pytest` : **89 tests** passent sous Linux (6 d'entre eux demandent TensorFlow et `tflite-micro`, sinon ils sont ignorés). Sous Windows, les tests qui compilent le
firmware sont ignorés car ils nécessitent g++ et des pseudo-terminaux (utilise WSL).

| Domaine | Ce qui est vérifié |
|---|---|
| Protocole PC | CRC (valeur de contrôle standard), aller-retour des trames, resynchronisation après bruit, trame corrompue rejetée, longueur excessive rejetée, 100 000 octets aléatoires sans fausse trame, décodage READY/RESULT/PREVIEW/ERROR, rejet des RESULT tronqués |
| Fichiers JPG | baseline, majuscules, progressif (conversion), CMYK (conversion), niveaux de gris, faux JPG (PNG renommé), fichier vide, fichier tronqué, limite de taille, avertissement EXIF |
| Annotation | taille conservée, cellules colorées au bon endroit, options, légende, aucune détection, sauvegarde PNG et JPG |
| Ports COM | tri des adaptateurs ESP32 (simulé), aucun port, message d'erreur lisible |
| Modèle | sha256 d'origine, formes, types, quantification, opérateurs couverts, aucun float, `model_data.cpp` identique octet par octet, détection et réparation d'un écart, **le modèle tourne dans TFLite Micro** (à 1 LSB près de TFLite), arena minimale < 100 Ko |
| Firmware compilé sur PC (g++, `-Werror`, ASan/UBSan) | CRC, analyseur de trames, analyseur des marqueurs JPEG, choix de la réduction DCT, post-traitement FOMO comparé à une implémentation Python indépendante, **redimension identique à Pillow** |
| Bout en bout (vrai client PC ↔ vraie machine d'états du firmware via pseudo-terminal) | détection avec aperçu, grande image (DCT 1/2), image grise et très haute, JPEG progressif, enchaînement de 4 images, JPG invalide/tronqué/CMYK (erreurs puis reprise), taille refusée avant allocation, **échec d'allocation**, **échec d'inférence**, **modèle non prêt**, **délai expiré côté ESP32**, CRC global faux, annulation, état incohérent, **blocs corrompus retransmis**, **déconnexion pendant le transfert**, port muet |
| Code spécifique ESP32 | contrôle de types (`-fsyntax-only`) contre des en-têtes qui reproduisent les API Arduino, JPEGDEC et TFLM. Ce contrôle a trouvé et permis de corriger 2 défauts. Ce n'est pas une compilation ESP32 (voir la ligne suivante). |
| Compilation ESP32 réelle (PlatformIO) | `pio run` pour `esp32s3-com` et `esp32s3-usb` (pioarduino 55.03.313, core 3.3.13, chaîne Xtensa) avec JPEGDEC 1.8.4 et 1.8.5 : **réussie, sans aucun avertissement** avec `-Wall -Wextra`. Flash 15 %, RAM statique 19 %. Elle a révélé le déplacement de `schema_generated.h` dans esp-tflite-micro 1.4, corrigé. |
| Projet PlatformIO | `platformio.ini` lisible, dossiers `src`/`include` présents, les deux environnements et leurs options USB (`tests/test_platformio_project.py`) |
| Interface | construction de la fenêtre, chargement d'image, affichage d'un résultat, effacement, refus d'un mauvais fichier, **parcours complet** connexion → DETECT → résultat contre le firmware hôte, détection d'une déconnexion |

Sur PC, le réseau de neurones du firmware hôte est remplacé par un **substitut sans IA**
(`tests/host/host_inference_stub.h`, statut « HOST STUB »). Il sert uniquement à tester le
transport et le traitement des données. L'inférence réelle n'a lieu que sur l'ESP32.

### Tests matériels (à faire par toi sur la carte)

**Aucun test n'a été exécuté sur une vraie ESP32-S3** : le firmware a été compilé pour l'ESP32-S3
avec PlatformIO, mais pas téléversé ni exécuté sur une carte. Procédure :

| # | Test | Comment | Résultat attendu |
|---|---|---|---|
| H1 | Compilation et téléversement | §3, §7 et §8 (Build puis Upload dans VS Code) | `[SUCCESS]` puis téléversement sans erreur ; sinon, voir §14 |
| H2 | Initialisation | Connect dans l'app, ou `python tools/device_cli.py --port COM5 info` | `model_ok=True`, in q=(1, −128), out q=(0.0039, −128), PSRAM ≈ 8 Mo, note l'« arena used » |
| H3 | Première détection | une image de ton jeu de validation, aperçu activé | cellules sur les déchets, inférence de l'ordre de quelques ms |
| H4 | Fidélité du prétraitement | `pip install -r requirements-dev.txt` puis `python tools/compare_with_reference.py --port COM5 --image val1.jpg --image val2.jpg …` (5 à 10 images) | écart moyen d'entrée < 3 niveaux, concordance des cellules > 95 %, « model only » ≤ 0,02 |
| H5 | Image invalide côté ESP32 | `python tools/device_cli.py --port COM5 detect fichier.png --raw`, puis un JPG tronqué avec `--raw` | ERROR NOT_JPEG puis DECODE_FAILED, et la carte reste utilisable |
| H6 | Délai expiré | `python tools/device_cli.py --port COM5 stall` | ERROR TIMEOUT après environ 5 s |
| H7 | Grande image | une photo de 3 à 4 Mo (12 Mpx) | résultat sans erreur ; note le temps de décodage |
| H8 | Mémoire stable | `python tools/device_cli.py --port COM5 detect photo.jpg --repeat 20` | 20 résultats identiques, PSRAM libre identique avant et après |
| H9 | Débranchement | débranche le câble pendant un envoi | message « ESP32 disconnected », reconnexion possible après rebranchement |
| H10 | Débits (prise UART) | 921600, puis 460800 si erreurs | aucune retransmission répétée dans le journal |

## Limites connues

* Firmware **compilé pour l'ESP32-S3 avec PlatformIO, mais pas testé sur une carte réelle**
  (voir H1–H10). Les points les plus probables à vérifier sur la carte : l'environnement qui
  correspond à la prise USB (§7) et la taille d'arena réellement utilisée (§15).
* JPEG progressifs : l'ESP32 n'en lit qu'une version au 1/8 ; l'application les convertit donc
  par défaut. Les JPEG arithmétiques, sans perte, 12 bits et CMYK nécessitent la conversion.
* Les sorties du modèle INT8 lui-même peuvent différer de `model.keras` : sur des images
  synthétiques, l'écart de probabilité atteignait jusqu'à 0,44 (moyenne des écarts maximaux
  0,08). Ce n'est pas dû au firmware ; évalue `model_int8.tflite` sur ton jeu de validation.
* FOMO localise des cellules de 8×8 px de l'entrée, pas des contours précis ; les régions sont
  des regroupements approximatifs.
* Une seule image à la fois ; débit limité par la prise UART à 921600 bauds (environ 80 Ko/s).
* L'orientation EXIF est ignorée volontairement, pour rester identique à l'entraînement.
