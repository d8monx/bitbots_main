# Checkpoint: DA3-Integration

Stand: Nacht vom 15. auf den 16.12.2026. Für einen neuen Chat: erst diese Datei lesen, dann `git status` und `git fetch`, weil sich der Stand seitdem geändert haben kann.

## Ziel

Depth Anything 3 (DA3) als eigener `depth`-Node in `bitbots_vision`, um Distanzen zu Ball, Robotern und Hindernissen zu bekommen (Bachelorprojekt).

## Wo was steht

| Was | Wo |
|---|---|
| Ausführlicher Plan | `DEPTH_ANYTHING_3_INTEGRATION.md`. „Schritt N“ meint immer Abschnitt 0 dort, nicht §N |
| Kürzerer, älterer Ablauf | `PLAN.md` (eigene Zählung 0–7) |
| Antworten auf Grundlagenfragen | `QUESTIONS.md` |
| Python-Prototyp (ONNX, CPU) | durch den C++-Handler ersetzt und gelöscht (siehe Git-Historie), Configs in `src/bitbots_vision/models/da3-*/` |
| Sim-Frames mit Kamerapose | `da3/data/da3_sim_test/` (`frames.json`, `intrinsics.json`) |
| Auswertungsskripte | `mde_evaluation/scripts/`. README und Maßband-Messungen (`annotations/`) nur auf `origin/mde` |
| Aufgaben | Obsidian-Planner, „Integrate Depth Anything 3 into bitbots_vision“ |

## Git

- Gearbeitet wird auf `integration`. Der im Plan genannte Branch `feature/da3-depth-node` existiert noch nicht.
- Der lokal bekannte `origin/main` ist vom 12.10. und enthält das native TensorRT-Backend (upstream bit-bots/bitbots_main#1119) nicht. Auf `integration` ist es per Cherry-Pick drin.
- Commit `ead0e4d43` (Schritt 10) und der Zwischenstand-Commit danach (diese Datei und die leere `onnx_session.hpp`) sind **nicht gepusht**. Das war so gewollt.
- Nicht committet: `DEPTH_ANYTHING_3_INTEGRATION.pdf` (veralteter Export), `da3/metadata.yaml` und `da3/da3_sim_test_0.mcap`.
- **Das `.mcap` ist 1,2 GB groß und nicht in `.gitignore`.** Kein `git add .` benutzen.

## Erledigt

- **Plan** an das TensorRT-Backend angepasst, mit der Version von `origin/integration` zusammengeführt und gepusht (`c13da9808`).
- **Schritt 10:** `resolve_model_path` ist jetzt eine freie Funktion in `model_path.hpp`/`.cpp` (Bibliothek `bitbots_vision_processing`), damit der `depth`-Node sein Modell genauso findet wie der `VisionNode`. Test: `test_model_path.cpp`. Build und alle 7 Tests von `bitbots_vision` waren grün. Der Node selbst wurde nicht gestartet.

## Gerade dran: Schritt 11.1, ONNX-Session-Setup auslagern

**Warum:** Der `depth`-Node soll DA3 mit derselben GPU/CPU-Auswahl laden wie RF-DETR. Am Verhalten von RF-DETR darf sich nichts ändern.

`include/bitbots_vision/onnx_session.hpp` ist angelegt, aber **leer**. Geplanter Inhalt:

```cpp
#pragma once

#include <onnxruntime/core/session/onnxruntime_cxx_api.h>

#include <memory>
#include <rclcpp/logger.hpp>
#include <string>

namespace bitbots_vision {

std::unique_ptr<Ort::Session> create_onnx_session(const Ort::Env& env, const std::string& onnx_file,
                                                  const rclcpp::Logger& logger);

}  // namespace bitbots_vision
```

Danach, in dieser Reihenfolge:

1. `src/onnx_session.cpp` anlegen. Aus `rfdetr_handler.cpp` ziehen um: `cpu_fallback_forced()`, `build_session_options()` und der erste Teil von `init_session()` (Datei prüfen, Session anlegen, bei GPU-Fehler zweiter Versuch nur mit CPU). Die beiden Helfer kommen in einen anonymen Namespace.
2. `src/onnx_session.cpp` in `CMakeLists.txt` zu `BITBOTS_VISION_LIB_SOURCES` hinzufügen, **nicht** zu `bitbots_vision_processing`. Diese Bibliothek soll ohne ONNX Runtime bleiben.
3. `RfdetrHandler` umstellen: `session_ = create_onnx_session(env_, model_path + "/onnx/rfdetr.onnx", logger_);`. Den alten Code und die Deklaration von `build_session_options` im Header löschen. Die Prüfung von `dets`, `labels` und `line_mask` bleibt im Handler, ebenso `env_`, weil sie länger leben muss als die Session.
4. Einen Test schreiben, der das installierte RF-DETR-Modell wirklich lädt und übersprungen wird, wenn es fehlt. `test_rfdetr_handler` lädt kein Modell und schützt diesen Umbau deshalb kaum, anders als der Plan in §6.1 behauptet.
5. Formatieren, bauen, testen, eigener `refactor:`-Commit.

## Danach

- **Schritt 11.2** (TensorRT-Engine auslagern) kann bis Schritt 24 warten. Der Code wird ohne TensorRT gar nicht kompiliert, ein grüner Build auf dem PC sagt darüber nichts aus.
- **Schritte 13–15:** Tiefen-Verarbeitung mit Unit-Tests. Braucht weder Modell noch Jetson.

## Offene Punkte und Risiken

- **Größtes Risiko:** Nimmt das TensorRT auf dem Jetson (JetPack 5) das DA3-Modell an? Die fertigen `onnx-community`-Modelle haben laut Plan dynamische Größen und Opset 18. Zuerst mit dem fertigen Modell testen. Dafür braucht es Zugang zum Jetson und die Zustimmung des Teams, ob schon gefragt wurde, ist nicht bekannt.
- **Vergleich ONNX gegen PyTorch (Schritt 7)** fehlt noch. Er bestätigt die Vorverarbeitung, bevor sie nach C++ übernommen wird.
- **Auf diesem PC liegt kein DA3-Modell**, der Prototyp läuft hier also nicht ohne Download.
- **§4 im Plan ist laut `PLAN.md` an zwei Stellen falsch:** Das GerdsenAI-Skript exportiert das Modell nicht, und die Normalisierung steckt nicht im Graphen. Betrifft auch die Schritte 5 und 6.
- **Mit Tutor oder Team klären:** Besitzer des Forks (falls noch nötig) und Auflösung des Modells.
- Unter `scripts/extracted/` sind rund 970 Rosbag-Bilder eingecheckt, die eher nicht ins Repo gehören.

## Entschieden

- **Keine Szenen-Rekonstruktion** (Gaussian Splatting, Blender) für Testdaten: zu viel Aufwand, unsicheres Ergebnis. Stattdessen echte Rosbags mit Bodenebene, Maßband-Messungen und MuJoCo als Funktionstest.
- **Vorerst kein eigener ONNX-Export**, solange die fertigen Modelle reichen.
- **Ein Commit pro Umbau**, damit man Fehler leicht zuordnen kann.

## Zusammenarbeit

- Der C++-Code entsteht gemeinsam: Claude erklärt zuerst, was der Code macht und warum, dann schreibt Milosz, und Claude schaut drüber. Claude schreibt Code, wenn Milosz darum bittet.
- Antworten auf Deutsch, Code und Kommentare auf Englisch.
- Nur pushen, wenn es ausdrücklich gewünscht ist.

## Befehle

Aus dem Hauptordner des Repos:

```bash
pixi run -e default build --packages-select bitbots_vision
pixi run -e default test --packages-select bitbots_vision
pixi run -e default pre-commit run --files <dateien>
```

`pre-commit` mit `--files` prüft und formatiert nur die angegebenen Dateien, `pixi run -e default format` das ganze Repo.
