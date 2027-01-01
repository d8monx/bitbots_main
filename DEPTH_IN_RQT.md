# Tiefenbild live in RQT ansehen

So startest du die Simulation mit dem Depth-Node und siehst Kamerabild und Tiefe nebeneinander.

Alle Befehle laufen im Ordner `bitbots_main`. Jeder Befehl bekommt ein eigenes Terminal und läuft weiter, bis du ihn mit `Strg+C` beendest.

## Vorher einmalig

1. Das Modell muss da sein: `model.onnx` und `model.onnx_data` in `src/bitbots_vision/models/da3-small/onnx/`. Die Dateien sind nicht im Git. Download: <https://huggingface.co/onnx-community/depth-anything-v3-small/tree/main/onnx>
2. Bauen, auch nach jeder Änderung am C++-Code:

   ```bash
   pixi run -e default build --packages-select bitbots_vision bitbots_bringup
   ```

   Nach einer frischen Installation einmal alles bauen, also ohne `--packages-select ...`.

## Starten

**Terminal 1: Zenoh-Router.** Über ihn finden sich die ROS-Nodes. Er muss zuerst laufen.

```bash
pixi run -e default zenoh
```

**Terminal 2: Simulation mit Tiefe.** Ton und Teamkommunikation sind aus.

```bash
pixi run -e default ros2 launch bitbots_bringup mujoco_simulation.launch.py depth:=true audio:=false teamcom:=false
```

Warte, bis im Log `bitbots_depth ready` steht.

**Terminal 3: Kamerabild**

```bash
ROS_DOMAIN_ID=11 pixi run -e default ros2 run rqt_image_view rqt_image_view /zed/zed_node/rgb/image_rect_color
```

**Terminal 4: Tiefenbild.** Rot ist nah, blau ist weit weg.

```bash
ROS_DOMAIN_ID=11 pixi run -e default ros2 run rqt_image_view rqt_image_view /depth/debug_image
```

`ROS_DOMAIN_ID=11` ist nötig, weil die Software des Roboters in einer eigenen Domain läuft. Ohne die Angabe bleibt das Fenster leer.

## Roboter spielen lassen

**Terminal 5:**

```bash
ROS_DOMAIN_ID=11 pixi run -e default ros2 run game_controller_hsl sim_gamestate.py
```

Sobald die Tastenliste erscheint, drückst du in diesem Terminal:

| Taste | Zustand |
|---|---|
| `3` | Playing: Der Roboter sucht den Ball, läuft hin und schießt |
| `0` | Initial: zurück zum Anfangszustand |

## Ball und Roboter verschieben

Öffne <http://localhost:8080> im Browser. Dort kannst du Ball und Roboter mit der Maus ziehen.

Oder per Befehl, zum Beispiel einen halben Meter in x-Richtung. Hier **ohne** `ROS_DOMAIN_ID=11`, denn die Simulation selbst läuft in der Standard-Domain:

```bash
pixi run -e default ros2 service call /move_ball bitbots_msgs/srv/MoveBall "{offset: {x: 0.5, y: 0.0, z: 0.0}}"
```

Ball zurück an den Anfang:

```bash
pixi run -e default ros2 service call /reset_ball std_srvs/srv/Empty
```

## Auf dem Laptop

Der Laptop ist für die volle Bildgröße zu langsam. Setze dort in `src/bitbots_vision/models/da3-small/model_config.yaml` vorübergehend eine kleinere Größe, zum Beispiel `width: 336` und `height: 196`. Beide Werte müssen durch 14 teilbar sein. Neu bauen musst du nicht, nur die Simulation neu starten.

Syncthing überträgt die Änderung auch auf den PC. Stell sie danach also zurück und committe sie nicht.

## Wenn etwas nicht klappt

| Problem | Ursache und Lösung |
|---|---|
| RQT-Fenster bleibt leer | `ROS_DOMAIN_ID=11` vergessen, oder der Zenoh-Router läuft nicht |
| `/depth/debug_image` fehlt | `depth:=true` vergessen, oder der Node hat sich beendet: im Log nach `bitbots_depth` suchen |
| `Could not start the depth node` | Modell fehlt, oder es wurde nach dem Herunterladen nicht gebaut |
| `Could not find the Qt platform plugin "wayland"` | Harmlos, das Fenster öffnet sich trotzdem |
| Bildrate prüfen | `ROS_DOMAIN_ID=11 pixi run -e default ros2 topic hz /depth/image` |

## Gut zu wissen

- Die Werte sind noch keine Meter, sondern nur relative Tiefe.
- Die Farben werden für jedes Bild neu skaliert. Zwei Bilder lassen sich deshalb nicht über die Farbe vergleichen.
- Weit entfernte Bälle sind im Tiefenbild nicht zu sehen, nahe schon.
