# Hand Mouse

Maus per Webcam mit der Hand steuern (Windows). Der Zeiger folgt den **Fingerknoecheln**, nicht der Fingerspitze, deshalb wackelt er beim Pinchen nicht. Das Verhalten entspricht der Luftmaus aus dem Jarvis-Projekt.

## Start

1. Python 3 installieren.
2. `start_hand_mouse.bat` doppelklicken. Beim ersten Mal werden die Pakete installiert und das Hand-Modell (~7 MB) automatisch geladen.
3. `start_unsichtbar.bat` startet ohne Vorschaufenster.

## Gesten

| Geste | Wirkung |
|---|---|
| Offene Hand / Zeigefinger | Zeiger folgt den Knoecheln |
| Daumen kommt zum Zeigefinger | Zeiger bleibt stehen |
| Daumen + Zeigefinger (Mittelfinger eingeknickt) | Klick. Halten und Hand bewegen = ziehen |
| Faust halten, hoch/runter | Scrollen |
| Victory 1,2 s still halten | Luftmaus an / aus |

## Tasten

Im Vorschaufenster: `+` / `-` Empfindlichkeit, `C` Mitte setzen, `S` Bildschirm wechseln, `O` Ring am Zeiger, `H` Vorschau verstecken, `P` Pause, `Q` / `Esc` beenden.

Ueberall: `Ctrl+Alt+M` an/aus, `Ctrl+Alt+H` Vorschau, `Ctrl+Alt+Q` beenden.

## Technik

MediaPipe HandLandmarker, OpenCV, pynput, One-Euro-Filter. Einstellungen stehen in `CONFIG` oben in `hand_mouse_jarvis.py`.
