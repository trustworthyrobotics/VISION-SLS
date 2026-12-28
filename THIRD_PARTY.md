# Third-party material

The [MIT licence](LICENSE) of this repository covers our own code and data. The files below come from others and keep their licences, whose texts are in [licenses](licenses).

| Files | Source | Licence |
| --- | --- | --- |
| `src/vision_sls/dyn/G1/g1_23dof.urdf`, `src/vision_sls/dyn/G1/meshes` | [unitree_ros](https://github.com/unitreerobotics/unitree_ros), `robots/g1_description`, unchanged | [BSD 3-Clause](licenses/unitree_ros.txt), Unitree Robotics |
| `expe/quad_perception/cf2p` | [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones), `gym_pybullet_drones/assets`: `cf2.dae` unchanged, `cf2p.urdf` with another scale and colour | [MIT](licenses/gym-pybullet-drones.txt), Jacopo Panerati |
| `expe/quad_perception/wall/table.obj`, `table.png` | [Bullet](https://github.com/bulletphysics/bullet3), `data/table`, unchanged; the other `.obj`, `.mtl` and `.urdf` files of `wall`, `plane_v4_snow` and `expe/parking_lot/plane_v2` are written after its `table` and `plane` | [zlib](licenses/bullet3.txt) |
| `patch_embed_forward` and `get_dino_v2_preprocess` in `src/vision_sls/perception/dinov2.py` | [DINOv2](https://github.com/facebookresearch/dinov2), modified as their docstrings tell. The network itself is downloaded on first use | [Apache 2.0](licenses/dinov2.txt), Meta Platforms |
| `expe/quad_perception/wall/brick1.jpg`, `brick1.png` | photo "Brick House Wall" by Paul IJsendoorn | CC0, according to the metadata of the photo |

`left_hand_index_0_link.STL`, `left_hand_index_1_link.STL`, `right_hand_index_0_link.STL` and `right_hand_index_1_link.STL` of the G1 have the names of files in `unitree_ros`, but differ from its current version.

**Other images.** The MIT licence of this repository does not cover these:

- `expe/quad_perception/wall`: `brick2`, `brick3`, `brick4`, `street`, `snow_left`, `snow_center`, `snow_right`, `myGradient*` and `UNADJUSTEDNONRAW_thumb_*`
- `expe/quad_perception/plane_v4_snow/snow_ground.png`
- `expe/parking_lot/plane_v2/background_v4.png`
