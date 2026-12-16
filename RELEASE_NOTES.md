# ZLD Nodes 1.1: box worlds, longer H3 video, faster sampling and Krea 2

ZLD Nodes 1.1 adds 21 nodes (146 in total) and updates 9. MiniMax H3 gets a box-world toolkit: a 3D planner built into the node for blocking out a scene, JiT-World conditioning and sampling, and guide renders for reference-to-video. Long H3 videos get RH-H3 Infinite support with window anchors and a reference budget. Speed work adds RACE Cache, Spectral Tracing and a velocity-profile scheduler. Editing adds RefKV Look-Ahead Edit and SliderField sweeps, and ReSeed Noise Init places several subjects before sampling starts. SurfShot can now invent unseen sides of a scene (SurfShot Lift, GenMap Geometry) and fill holes from extra photos. Krea 2 joins the supported models across the splat, RoSIE and caching nodes.

Every node now has its own version and update history, shown under its README heading and in its ComfyUI description, and `CHANGELOG.md` lists what changed in each release. Saved 1.0 workflows load unchanged.

## Short version (for the registry or a social post)

ZLD Nodes 1.1: 21 new training-free nodes (146 total). Box-world planning for MiniMax H3, longer H3 video, RACE Cache and Spectral Tracing speed-ups, RefKV editing, ReSeed multi-subject noise, and Krea 2 support. Every node is now versioned with an update history.

## Notes

- All nodes were tested end to end on small random-weight versions of the target models built from ComfyUI's own model code. That checks wiring, shapes and exact reductions, not image or audio quality on real checkpoints.
- Full list of changes: `CHANGELOG.md`.
