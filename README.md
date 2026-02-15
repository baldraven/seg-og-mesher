# seg-mesher
<img src="illustration.png" alt="illustration" width="800"/>

`seg-mesher` automatically process massive and defective geometries to generate an all quad or all hex mesh.

line soup -> all quad mesh

triangle soup  -> all hex mesh

**Implementation status**

| Dimension | Segmentation | Meshing |
|---|---|---|
| 2D | Yes (exact + rasterisation distance field) | Yes |
| 3D | Yes (exact distance field) | Not yet |

Tested on Windows and Linux.

**Supported formats**

| Role | Format(s) |
|---|---|
| 2D line soup input | `.obj`, `.msh`* |
| 3D triangle soup input | `.stl` |
| Intermediate segmentation | `.npy` |
| Mesh segmentation and final output | `.geogram` |

*Can convert .msh to .obj.

Usage of [GMSH](https://gmsh.info/) is recommended to generate .msh out of implicit geometries, as generating directly .obj with it only seems to keep the vertices.

## Quickstart

Install [Rust](https://rust-lang.org/tools/install/), then run in the cloned repository `cargo run --release -- --help` command to see all the options.


Segmentation + 2d meshing :
```
cargo run --release -- pipeline --input input/2d/
```

Generate screen captures of 2D output with [Graphite](https://github.com/BrunoLevy/GraphiteThree):
```
graphite generate_caps.lua
```
