# Real2SimGripper

Galaxea R1 video-to-simulation pipeline. This release branch contains actual project source in this directory. The dgx56 working tree, Agent 1 runtime RAS checkout and historical submodule are described in [目录与验收](docs/mobile/LAYOUT_AND_VALIDATION.md). Server-run media, weights and fixtures are prepared separately.

| Directory | Responsibility |
| --- | --- |
| `pipeline/agent1/` | Scene, scale, cameras, objects and support geometry |
| `pipeline/agent2/hand/` and `pipeline/agent2/hoi/` | ViDiHand2 and EgoFound3R inputs, plus AGILE and 4D-HOF contact-window adapters |
| `pipeline/agent3/` | Stage 0 retargeting and preflight, Stage 1 executable pair, Stage 2 physics and media |
| `pipeline/vlm/` | Optional visual/model guidance for candidate generation |

## Entry points

From this directory on Linux:

```bash
python3 pipeline/video_to_r1.py --help
python3 pipeline/validate_mobile_suite.py --help
bash pipeline/dependencies/fetch_source.sh GalaxeaManipSim
```

The pinned [dependency manifest](pipeline/dependencies/sources.tsv) and [setup and recovery notes](pipeline/dependencies/README.md) include ViDiHand2 V2.
The dgx56 suite uses local frozen inputs, linked meshes, calibration and traces. On a new machine, provide these through a case manifest and use local Python, R1 assets and aligned inputs. Historical scene packages, raw videos, checkpoints and run media stay on the data server. Historical links in the notes refer to that server workspace.

- [Current pipeline and launch commands](docs/mobile/README.md)
- [Agent handoffs](docs/agents/README.md)
- [Format](docs/data/format.md)
- [Layout and validation](docs/mobile/LAYOUT_AND_VALIDATION.md)
