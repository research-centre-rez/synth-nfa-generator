import json
import matplotlib.pyplot as plt
from copy import deepcopy

from synthnf.utils import imwrite_dict_as_instances
from synthnf.utils import bbox
import cv2
from scipy.ndimage import binary_fill_holes

import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import drjit as dr
import imageio.v2 as imageio
import mitsuba as mi
import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.ndimage as ndi
from tqdm.auto import tqdm

import synthnf.mesh_geometry as mg
import synthnf.oxides as ox
import synthnf.scene_spec as ss
import synthnf.scene_variation as sv
from synthnf import assets

InstanceMask = npt.NDArray
Image = npt.NDArray

material_id = "shared_rod_material"
grids_material_id = "shared_grid_material"

porcelain_plastic = mi.load_dict({
    "type": "roughplastic",
    "distribution": "ggx",
    "int_ior": 1.5,
    "ext_ior": 1.0,
    "alpha": 0.125,
    "diffuse_reflectance": {
        "type": "rgb",
        "value": [0.62, 0.60, 0.76],
    },
})

@dataclass
class NfaShapeLabels:
    rod_masks_dict: dict[str, np.ndarray]
    grid_masks_dict: dict[str, np.ndarray]
    nozzle_masks_dict: dict[str, np.ndarray]

    def plot(self, ax):

        dicts = self.rod_masks_dict |self.grid_masks_dict|self.nozzle_masks_dict
        m =None
        for i,v in enumerate(dicts.values()):
            if m is None:
                m = v
            else:
                m = m +(i+1)*v
        if m is not None:
            ax.imshow(m)

@dataclass
class RenderResult:
    raw_rgba: Image
    raw_gray: Image
    render_scene: mi.SceneParameters
    denoised_rgba: Image | None = None
    denoised_gray: Image | None = None
    label_shape_instances: NfaShapeLabels|None = None
    label_oxide: Image | None = None

    def save_to_folder(self, frame_dirpath:Path):
        frame_dirpath.mkdir(exist_ok=True,parents=True)
        if self.denoised_rgba is not None:
            imageio.imwrite(
                frame_dirpath/'frame.png',
                np.uint8(self.denoised_rgba[:,:,:3]*255)
            )
        imageio.imwrite(
            frame_dirpath/'raw_rgb.png',
            np.uint8(self.raw_rgba[:,:,:3]*255)
        )
        oxides = self.label_oxide # binary
        if oxides is not None:
            imageio.imwrite(
                frame_dirpath/'oxides.png',
                np.dstack([np.uint8(oxides)*255]*3)
            )

        label_shape_instances = self.label_shape_instances
        if label_shape_instances is None:
            return
        
        if label_shape_instances.grid_masks_dict is not None:
            imwrite_dict_as_instances(
                frame_dirpath/'grids.png',
                label_shape_instances.grid_masks_dict
            )
        if label_shape_instances.rod_masks_dict is not None:
            imwrite_dict_as_instances(
                frame_dirpath/'rods.png',
                label_shape_instances.rod_masks_dict
            )
        if label_shape_instances.nozzle_masks_dict is not None:
            imwrite_dict_as_instances(
                frame_dirpath/'nozzles.png',
                label_shape_instances.nozzle_masks_dict
            )    

    def plot(self,figsize = None):
        _, _axs = plt.subplots(3, 1, figsize=figsize)
        _axs[0].imshow(self.raw_rgba)
        if self.label_oxide is not None:
            _axs[1].imshow(self.label_oxide)
        if self.label_shape_instances is not None:
            self.label_shape_instances.plot(_axs[2])


@dataclass
class MitsubaElement:
    element_key: str
    element_dict: dict[str, Any]# could be mitsuba shape object, not a dictionary

    def to_dict(self):
        if issubclass(type(self.element_dict),mi.Object):
            return {self.element_key:self.element_dict}

        inner_out_dict = {}
        for k, v in self.element_dict.items():
            if isinstance(v, MitsubaElement):
                inner_out_dict[k] = v.to_dict()
            else:
                inner_out_dict[k] = v

        return {self.element_key: inner_out_dict} 
    

class MitsubaEmitterObject:
    def __init__(self, scene_key,emitter_object):
        self.scene_key = scene_key
        self.emitter = emitter_object

    @staticmethod
    def from_specification(emitter_key:str, es:ss.PanelEmitterSpec):
        obj =mi.load_dict({
            "type": "rectangle",
            "to_world": (
                mi.ScalarAffineTransform4f()
                .look_at(
                    origin=es.lookat_origin_xyz,
                    target=es.lookat_target_xyz,
                    up=es.lookat_up_xyz,
                )
                # divided by to because recangle original
                # size is 2x2
                .scale([es.panel_width / 2, es.panel_height / 2, 1])
            ),
            "emitter": {
                "type": "area",
                "radiance": {
                    "type": "rgb",
                    "value": es.intensity,
                },
            },
        }) 
        return MitsubaEmitterObject(emitter_key,obj     )


@dataclass
class MitsubaSensorDefinition:
    def __init__(
        self,definition_dict:dict,
        to_world:mi.ScalarAffineTransform4f
    ):
        self.cam_definition_dict = definition_dict
        self.to_world = to_world
        
        film = definition_dict.get('film',{})
        if 'width' not in film or 'height' not in film:
            raise ValueError(
                "Camera defintion does not contain explicit film resolution. "
                "Add film.height and film.width."
            )
        self.res_x = definition_dict['film']['width']
        self.res_y = definition_dict['film']['height']

    def to_mitsuba_object(self,filter_type = None,medium:mi.Object|None = None) -> mi.Sensor:

        cam_def = deepcopy(self.cam_definition_dict)
        # the way to duplicate tranfromation:
        cam_def['to_world'] = mi.ScalarAffineTransform4f(self.to_world)
        if filter_type is not None:
            cam_def['film']['rfilter']['type'] = filter_type
        if medium is not None:
            cam_def['medium'] = medium
        return mi.load_dict(cam_def)

    @staticmethod
    def from_specification(sensor_spec:ss.PerspectiveSensorSpec):
        to_world = mi.ScalarTransform4f().look_at(
            origin=sensor_spec.lookat_origin_xyz,
            target=sensor_spec.lookat_target_xyz,
            up=sensor_spec.lookat_up_xyz,
        )
        main_cam = {
            "type": "perspective",
            "fov": sensor_spec.field_of_view,
            "far_clip": sensor_spec.far_clip,
            "film": {
                "type": "hdrfilm",
                "pixel_format": "rgba",
                "width": sensor_spec.resolution_x,
                "height": sensor_spec.resolution_y,
                "rfilter": {
                    "type": "tent"
                },
            },
        }
        
        return MitsubaSensorDefinition(main_cam,to_world)
class MitsubaMediumObject:
    MEDIUM_SCENE_KEY = 'medium'
    def __init__(self,content:mi.Object,boundaries:mi.Object):
        self.scene_key = MitsubaMediumObject.MEDIUM_SCENE_KEY
        self.content = content
        self.boundaries = boundaries

    @staticmethod
    def from_specification(medium_spec:ss.HeterogenousMediumSpec):

        volume_spec = medium_spec.volume_spec
        density_grid = create_density_grid(
            volume_spec.resolution,
            volume_spec.smooth_sigma,
            volume_spec.density,
            volume_spec.heterogenity_noise_max,
        )

        grid_to_world = mi.ScalarTransform4f.scale([volume_spec.cube_width] * 3)

        if volume_spec.centered_to_origin:
            grid_to_world = (
                mi.ScalarTransform4f.translate([-volume_spec.cube_width / 2] * 3)
                @ grid_to_world
            )

        medium_content =mi.load_dict({
            "type": "heterogeneous",
            "sigma_t": {
                "type": "gridvolume",
                "grid": density_grid,
                "to_world": grid_to_world,
            },
            "albedo": {
                "type": "rgb",
                "value": medium_spec.albedo.to_rgb_tuple(),
            },
            "phase": {"type": "hg", "g": medium_spec.hg_phase_g},
            "scale": medium_spec.scale,
        })
        medium_boundaries = mi.load_dict({
            "type": "cube",  # it will be cylinder in the future
            "to_world": grid_to_world,
            # Index-matched boundary: not visible as a surface.
            "bsdf":  {"type": "null"},
            "interior": medium_content,
        })

        return MitsubaMediumObject(medium_content, medium_boundaries)

class MitsubaFuelRodShape:
    OXIDE_ATTRIBUTE_NAME='oxide_label'
    def __init__(
        self,scene_key:str,
        shape:mi.Shape, 
        rod_start_xyz:np.ndarray,
        rod_end_xyz:np.ndarray,
        is_textured:bool = False,
        is_front_row:bool = False,
    ):
        self.shape = shape
        self.is_textured = is_textured
        self.scene_key = scene_key
        self.is_front_row= is_front_row
        self.rod_start_xyz = rod_start_xyz
        self.rod_end_xyz = rod_end_xyz

    @staticmethod
    def from_specification(
        rod_key:str,
        rod_spec:ss.FuelRodSpec,
        rod_base_material:mi.Object,
        rod_texture:mi.Texture|None = None,
        is_front_row = False,
    ):
        material = rod_base_material
        if rod_texture is not None:
            material = mi.load_dict({
                "type": "blendbsdf",
                "weight": rod_texture,
                "bsdf_0": material,
                "bsdf_1": porcelain_plastic
            })

        rod_start = np.array(rod_spec.xyz) - [0, 0, rod_spec.height / 2]
        rod_end =  np.array(rod_spec.xyz) + [0, 0, rod_spec.height / 2]
        rod_dict = {
            "type": "cylinder",
            "radius": rod_spec.radius,
            "p0": rod_start,
            "p1": rod_end, 
            "material": material
        }
        rod_obj = mi.load_dict(rod_dict)
        if rod_texture is not None:
            rod_obj.add_texture_attribute(
                MitsubaFuelRodShape.OXIDE_ATTRIBUTE_NAME,
                rod_texture,
            )
        return MitsubaFuelRodShape(
            rod_key,
            rod_obj,
            rod_start,
            rod_end,
            is_textured=rod_texture is not None,
            is_front_row = is_front_row
        )

class MitsubaGridShape:
    def __init__(self,scene_key,shape:mi.Shape):
        self.scene_key = scene_key
        self.shape = shape

    @staticmethod
    def from_specification(
        scene_key:str,
        grid_spec:ss.SpacerGridSpec, 
        rods_shape_spec: ss.RodsHexagonSpec|ss.RodsSquareSpec,
        material:mi.Object,
    ):
        tooth_ply_path = assets.get_asset_path(grid_spec.tooth_ply_filename)
        fourface_tooth_square_scene_el = mg.spacer_grid(
            tooth_ply_path,
            rods_per_face=rods_shape_spec.row_number,
            rod_width_mm=rods_shape_spec.rod_radius * 2,
            gap_width_mm=rods_shape_spec.offset - rods_shape_spec.rod_radius * 2,
            is_hexagon=False,
        )

        grid = mi.load_dict({
            "type": "ply",
            "filename": fourface_tooth_square_scene_el["filename"],
            # "face_normals": False,
            # "flip_normals":False,
            "to_world": mi.ScalarTransform4f().translate(
                (0, 0, grid_spec.z_location)
            )@ mi.ScalarTransform4f().rotate([0,1,0], grid_spec.rotation),
            "material": material,
        })
        return MitsubaGridShape(scene_key,grid)

class MitsubaNozzleShape:
    def __init__(self,scene_key,shape:mi.Shape):
        self.scene_key = scene_key
        self.shape = shape

    @staticmethod
    def from_specification(
        scene_key:str,
        grid_spec:ss.SpacerGridSpec, 
        rods_shape_spec: ss.RodsHexagonSpec|ss.RodsSquareSpec,
        material:mi.Object,
    ):
        tooth_ply_path = assets.get_asset_path(grid_spec.tooth_ply_filename)
        fourface_tooth_square_scene_el = mg.spacer_grid(
            tooth_ply_path,
            rods_per_face=rods_shape_spec.row_number,
            rod_width_mm=rods_shape_spec.rod_radius * 2,
            gap_width_mm=rods_shape_spec.offset - rods_shape_spec.rod_radius * 2,
            is_hexagon=False,
        )

        grid = mi.load_dict({
            "type": "ply",
            "filename": fourface_tooth_square_scene_el["filename"],
            # "face_normals": False,
            # "flip_normals":False,
            "to_world": mi.ScalarTransform4f().translate(
                (0, 0, grid_spec.z_location)
            )@ mi.ScalarTransform4f().rotate([0,1,0], grid_spec.rotation),
            "material": material,
        })
        return MitsubaGridShape(scene_key,grid)


class MitsubaEnvMapObject:
    ENV_MAP_NAME = 'env_map'
    def __init__(self, env_map:mi.Object):
        self.scene_key = MitsubaEnvMapObject.ENV_MAP_NAME
        self.env_map = env_map

    @staticmethod
    def from_specification(env_map_spec:ss.EnvironmentMapSpec):
        filepath = assets.get_asset_path(env_map_spec.env_map_file)
        lr_angle = env_map_spec.rot_left_right_angle
        env_map = mi.load_dict(
            {
                "type": "envmap",
                "filename": filepath,
                "scale": env_map_spec.intensity_scale,
                "to_world": (
                    mi.ScalarAffineTransform4f()
                    .rotate((0, 0, 1), angle=lr_angle)
                    .rotate((1, 0, 0), angle=90)
                    .scale(0.5)
                ),
            },
        )
        return MitsubaEnvMapObject(env_map) 

@dataclass(frozen=True)
class MitsubaScene:
    inspection_scene:ss.InspectionScene

    rods: list[MitsubaFuelRodShape]
    grids: list[MitsubaGridShape]
    nozzle_pieces: list[MitsubaNozzleShape]
    main_camera:MitsubaSensorDefinition
    emitters: list[MitsubaEmitterObject] 
    lbl_rod_names:list[str] = field(default_factory=lambda: list())
    lbl_grid_names:list[str] = field(default_factory=lambda: list())
    lbl_nozzle_names:list[str] = field(default_factory = lambda: list())
    env_map: MitsubaEnvMapObject | None = None
    medium:  MitsubaMediumObject | None = None

    @staticmethod
    def from_inspection_scene(inspection_scene: ss.InspectionScene, krng, *keys):
        nfa_spec = inspection_scene.nfa_spec
        
        # material preparation phaes
        rod_no_texture_material = convert_to_mitsuba_material(ss.MaterialBSDFSpec())
        grids_material = convert_to_mitsuba_material(ss.MaterialBSDFSpec())
        if nfa_spec is not None:
            rods_material_spec = nfa_spec.rods_material_spec
            if rods_material_spec is not None:
                rod_no_texture_material = convert_to_mitsuba_material(rods_material_spec)
            if nfa_spec.grids_material_spec is not None:
                grids_material = convert_to_mitsuba_material(nfa_spec.grids_material_spec)



        # rods preparation phase
        rods_objects = []
        if nfa_spec is not None:
            rods_objects = construct_rod_objects(
                nfa_spec, 
                rod_no_texture_material,
                inspection_scene.cam_ring_spec.face_num,
                krng,
                "rods",
                *keys,
            )
        
        # grids
        grids_shapes = []
        if nfa_spec is not None:
            grids_shapes = [
                MitsubaGridShape.from_specification(
                    f"grid_{i}",
                    grid_spec,
                    nfa_spec.rods_shape_spec,
                    grids_material,
                )
                for i, grid_spec in enumerate(nfa_spec.grids_specs)
                if grid_spec.enabled
            ]

        # nozzles 
        nozzle_shapes = []
        if nfa_spec and nfa_spec.nozzle_enabled:
            rods_specs = nfa_spec.rods_bundle.rods_specs
            rod_xs = np.array([rod.xyz[0] for rod in rods_specs])
            fuel_width = np.max(rod_xs) - np.min(rod_xs) + rods_specs[0].radius
            top_z = np.max([(r.xyz[2] + r.height/2) for r in rods_specs])
            bottom_z = np.min([(r.xyz[2] - r.height/2) for r in rods_specs])
            # INFO: nozzle material is the same as grids_material for now
            nozzle_shapes = generate_nozzle(
                top_z,
                bottom_z,
                fuel_width,
                grids_material,
            )

        # sensors 
        if len(inspection_scene.cam_ring_spec.sensor_specs) > 1:
            warnings.warn("More than 1 camera found. Only the first was used")
        sens_spec= inspection_scene.cam_ring_spec.sensor_specs[0]
        sensor = MitsubaSensorDefinition.from_specification(sens_spec)
        
        #emitter
        emitters = [
            MitsubaEmitterObject.from_specification(f'emitter_{i}', es)
            for i, es in enumerate(inspection_scene.cam_ring_spec.emitter_specs)
        ]

        # env map
        env_map = None
        if inspection_scene.env_map_spec:
            env_map = MitsubaEnvMapObject.from_specification(
                 inspection_scene.env_map_spec
            )

        # medium
        medium = None
        medium_spec = inspection_scene.medium_spec
        if medium_spec is not None and medium_spec.enabled:
            medium = MitsubaMediumObject.from_specification(medium_spec)

        return MitsubaScene(
            inspection_scene ,
            rods = rods_objects,
            grids = grids_shapes,
            main_camera = sensor,
            emitters = emitters,
            nozzle_pieces = nozzle_shapes,
            lbl_rod_names = [r.scene_key for r in rods_objects if r.is_front_row],
            lbl_grid_names = [r.scene_key for r in grids_shapes],
            lbl_nozzle_names = [r.scene_key for r in nozzle_shapes ],
            env_map = env_map,
            medium = medium
        )

    def to_scene_dict(self):
        if self.medium is not None:
            integrator = mi.load_dict({
                "type": "volpathmis",
                "max_depth": 8,
                "rr_depth": 5,
            })
        else:
            integrator = mi.load_dict({"type": "path"})
        scene_dict = {
            "type": "scene",
            "integrator":integrator
        }
        for r in self.rods:
            scene_dict[r.scene_key] = r.shape
        for g in self.grids:
            scene_dict[g.scene_key] = g.shape
        for n in self.nozzle_pieces:
            scene_dict[n.scene_key] = n.shape
        for e in self.emitters:
            scene_dict[e.scene_key] = e.emitter
        if self.env_map is not None:
            scene_dict[self.env_map.scene_key] = self.env_map.env_map
        if self.medium is not None:
            scene_dict[self.medium.scene_key] = self.medium.boundaries

        return scene_dict


    def render_frames(
        self,
        output_dir: Path,
        krng: sv.KeyedRNG,
        *keys:list,
        n_frames:int|None = None,
        frames_zs:list[float]|None = None,
        spp=32,
        replace_existing=True,
        top_down=True,
        oxide_labels=False,
        structure_labels=False,
        denoise = False,
    ):
        if n_frames is None and frames_zs is None:
            raise ValueError("One of `n_frames` or `frames_zs` must be set")
        if n_frames is not None and frames_zs is not None:
            raise ValueError("Parameters `n_frames` and `frames_zs` cannot be both set")

        if frames_zs is None:
            if len(self.rods) ==0 :
                raise RuntimeError(
                    "Cannot calculate camera path without any rods. "
                    "Use `frames_zs` instead."
                )

            rod = self.rods[0]
            frames_zs = np.linspace(
                rod.rod_start_xyz[2],
                rod.rod_end_xyz[2],
                n_frames,
            )
            if top_down:  # negative z-coords points down
                frames_zs = np.flip(frames_zs)
        else:
            frames_zs = np.array(frames_zs)
        

        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)


        # moving parts are camera + emmiters (cam ring)
        emitter_keys = [el.scene_key for el in self.emitters]
        moving_elements = emitter_keys 
        # the camera movement is done in mi.render


        frame_ids = np.arange(len(frames_zs))
        if not replace_existing:
            valid_ids = [
                int(p.stem) for p in output_dir.glob("frame_[0-9][0-9][0-9][0-9][0-9]")
            ]
            frame_ids = np.delete(frame_ids, valid_ids)

        frames_zs = frames_zs[np.int32(frame_ids)]
        
        scene_dict = self.to_scene_dict()
        scene = mi.load_dict(scene_dict, optimize = False)
        
        traversed_scene = mi.traverse(scene)
        
        orig_transform_matrices = {
            k: traversed_scene[f"{k}.to_world"].matrix
            for k in moving_elements
        }
        # pbar = tqdm(total=len(frames_zs), desc="Rendering", disable=not progress)

        for i,step_z in enumerate(frames_zs):
            move_trans = mi.Transform4f.translate([0, 0, float(step_z)])
            for k in moving_elements:
                transform = mi.AffineTransform4f( orig_transform_matrices[k])
                new_to_world = move_trans @ transform
                traversed_scene[f"{k}.to_world"] = new_to_world

            traversed_scene.update()
            seed = int(np.abs(krng.int32(*keys, step_z)))
            # render frames HERE

            new_to_world = move_trans @ self.main_camera.to_world
            sliced_affine = mi.ScalarAffineTransform4f(dr.slice(new_to_world.matrix))
            render_res =  render_frame(
                MitsubaSensorDefinition(self.main_camera.cam_definition_dict, sliced_affine),
                scene,
                spp = spp,
                seed = seed,
                medium = self.medium,
                oxide_labels=oxide_labels,
                structure_labels=structure_labels,
                denoise = denoise,
                lbl_rod_names = self.lbl_rod_names,
                lbl_grid_names = self.lbl_grid_names,
                lbl_nozzle_names = self.lbl_nozzle_names,
            )
                
            frame_dirpath = output_dir/f'frame_{i:05}'
            if not replace_existing and frame_dirpath.exists():
                continue
            render_res.save_to_folder(frame_dirpath)


    def render(
        self,
        spp=256,
        denoise=False,
        structure_labels=False,
        oxide_labels=False,
    ) -> RenderResult:
        scene_dict = self.to_scene_dict()

        scene = mi.load_dict(scene_dict, optimize = False)
        return render_frame(
            self.main_camera,
            scene,
            spp = spp,
            medium = self.medium,
            oxide_labels=oxide_labels,
            structure_labels=structure_labels,
            denoise = denoise,
            lbl_rod_names = self.lbl_rod_names,
            lbl_grid_names = self.lbl_grid_names,
            lbl_nozzle_names = self.lbl_nozzle_names,
        )
        



@dataclass
class PostProcessRenderingVariation:
    noise_denoise_blend: sv.MultiplicativeScalarUniformVariationSpecs = (
        sv.MultiplicativeScalarUniformVariationSpecs()
    )

    def sample(self, render_result: RenderResult, krng, *keys):
        alpha = self.noise_denoise_blend.sample(1, krng, *keys)

        return (
            alpha * render_result.denoised_rgba + (1 - alpha) * render_result.raw_rgba
        )


def create_manual_conductor(eta_spectrum, k_spectrum, alpha_u=None, alpha_v=None):
    mat = {
        "eta": {
            "type": "spectrum",
            "value": eta_spectrum,
        },
        "k": {
            "type": "spectrum",
            "value": k_spectrum,
        },
        # "distribution": "ggx",
        # "sample_visible": False,
    }
    if alpha_u is not None and alpha_v is not None:
        mat["type"] = "roughconductor"
        mat["alpha_u"] = alpha_u
        mat["alpha_v"] = alpha_v
    else:
        mat["type"] = "conductor"

    return mat


def inconel_conductor(alpha_u=None, alpha_v=None):
    df_zirconium = pd.read_csv(assets.get_asset_path("spectrum_inconel.csv"))
    wv = df_zirconium["wavelength"] * 1000
    n = df_zirconium["n"]
    eta = df_zirconium["k"]
    eta_spectrum = list(zip(wv, n))
    k_spectrum = list(zip(wv, eta))
    return create_manual_conductor(
        eta_spectrum, k_spectrum, alpha_u=alpha_u, alpha_v=alpha_v
    )


def zirconium_conductor(alpha_u=None, alpha_v=None):
    df_zirconium = pd.read_csv(assets.get_asset_path("spectrum_zirconium.csv"))
    wv = df_zirconium["wavelength"] * 1000
    n = df_zirconium["n"]
    eta = df_zirconium["k"]
    eta_spectrum = list(zip(wv, n))
    k_spectrum = list(zip(wv, eta))
    return create_manual_conductor(
        eta_spectrum, k_spectrum, alpha_u=alpha_u, alpha_v=alpha_v
    )


def convert_to_mitsuba_material(material_definition) -> dict[str,Any]:
    """Convert material specification to mitsuba scene dictionary. """
    definition = {}

    if isinstance(material_definition, ss.MaterialOxidizedConductorSpec):
        blend_val = float(np.clip(material_definition.oxidation_amount, 0, 1))

        definition = {
            "type": "blendbsdf",
            "weight": {"type": "spectrum", "value": blend_val},
            "rods_cladding": convert_to_mitsuba_material(
                material_definition.conductor_spec
            ),
            "background_oxidation": convert_to_mitsuba_material(
                material_definition.oxidation_spec
            ),
        }
    elif isinstance(material_definition, ss.MaterialNamedAnyConductorSpec):
        if material_definition.conductor_name == "custom_Zircon":
            if material_definition.rough_conductor_spec is None:
                definition = zirconium_conductor()
            else:
                rcs = material_definition.rough_conductor_spec
                definition = zirconium_conductor(rcs.alpha_u, rcs.alpha_v)
        elif material_definition.conductor_name == "custom_Inconel":
            if material_definition.rough_conductor_spec is None:
                definition = inconel_conductor()
            else:
                rcs = material_definition.rough_conductor_spec
                definition = inconel_conductor(rcs.alpha_u, rcs.alpha_v)
        elif material_definition.conductor_name == "custom_Porcelain":
            definition = porcelain_plastic
        else:
            definition = {"material": material_definition.conductor_name}
            if material_definition.rough_conductor_spec is None:
                definition["type"] = "conductor"
            else:
                rcs = material_definition.rough_conductor_spec
                definition["type"] = "roughconductor"
                definition["alpha_u"] = rcs.alpha_u
                definition["alpha_v"] = rcs.alpha_v
    elif isinstance(material_definition, ss.MaterialOxideLayer):
        definition = {
            "type": "roughplastic",
            "distribution": "ggx",
            "alpha": 0.5,
            "int_ior": 1.0,  # 1.61,
            "ext_ior": 1.325,  # water
            "diffuse_reflectance": {
                "type": "rgb",
                "value": material_definition.gray_scale,
            },
        }
    elif isinstance(material_definition, ss.MaterialBSDFSpec):
        rgb = (material_definition.r, material_definition.g, material_definition.b)

        definition = {"type": "diffuse", "reflectance": {"type": "rgb", "value": rgb}}
    else:
        raise TypeError("Material is not known type")

    return definition


def create_density_grid(
    grid_resolution: int,
    smooth_sigma: float,
    medium_density: float,
    heterogenity_noise_max: float,
    grid_seed=42,
):
    # TODO this shoul not be finxed
    rng = np.random.default_rng(grid_seed)

    xyz_res = [grid_resolution] * 3
    noise = rng.random(xyz_res).astype(np.float32)
    noise = ndi.gaussian_filter(noise, sigma=smooth_sigma)

    # Normalize to 0..1
    noise -= noise.min()
    noise /= noise.max()

    # Add base water density plus turbulent variation
    density = medium_density + heterogenity_noise_max * noise

    # Mitsuba expects a 4D grid: X, Y, Z, channels
    density_grid = density[..., None]
    return mi.VolumeGrid(mi.TensorXf(density_grid))




def srgb_bitmap(arr) -> np.ndarray|None:
    if arr is None:
        return None

    bmp = mi.Bitmap(arr).convert(
        pixel_format=mi.Bitmap.PixelFormat.RGBA,
        component_format=mi.Struct.Type.Float32,
        srgb_gamma=True,
    )
    return np.array(bmp)


def clean_rod_mask_jittering(mask):
    m = ndi.binary_opening(mask, np.ones((mask.shape[0] // 2, 1)))
    return mask * m


def dump_scene_params(inspection_scene, filename):
    dict_serialized_scene = asdict(inspection_scene)
    scene_parameters = {
        "scene": dict_serialized_scene,
        "timestamp": datetime.now().strftime("%Y%m%d-%H:%M:%S"),
        "note": "",
    }

    with open(filename, "w") as f:
        json.dump(scene_parameters, f)



def generate_nozzle(
    top_z,
    bottom_z,
    nozzle_width,
    nozzle_material_dict,
    nozzle_rod_radius_mm=7,
) -> list[MitsubaNozzleShape]:
    nozzle_width = float(nozzle_width) *1.05
    top_start = top_z + 30 #mm
    nozzle_pieces = []

    nozzle_bot = mi.load_dict({
        "type": "ply",
        "filename": assets.get_asset_path("nozzle_bottom.ply"),
        "material": nozzle_material_dict,
        "to_world": mi.ScalarAffineTransform4f.translate([0, 0, bottom_z]) @ mi.ScalarAffineTransform4f.scale(nozzle_width) 
    })
    nozzle_pieces.append( MitsubaNozzleShape('nozzle_bot',nozzle_bot))

    nozzle_top = mi.load_dict({
        "type": "ply",
        "filename": assets.get_asset_path("nozzle_top.ply"),
        "material": nozzle_material_dict,
        "to_world": mi.ScalarAffineTransform4f.translate([0, 0, top_start])
        @ mi.ScalarAffineTransform4f.scale(nozzle_width),
    })
    nozzle_pieces.append( MitsubaNozzleShape('nozzle_top',nozzle_top))

    # generate rods holding top, bottom and fuel together
    rod_n = 5
    scale_idcs = np.ones((rod_n, rod_n))
    scale_idcs[[0, 4, 4, 0], [0, 4, 0, 4]] = 0.8
    x = np.linspace(0, 1, rod_n) - 0.5
    y = np.linspace(0, 1, rod_n) - 0.5

    xs, ys = np.meshgrid(x, y)
    xs = xs * scale_idcs * nozzle_width * 0.8
    ys = ys * scale_idcs * nozzle_width * 0.8

    for nzr_i, (x, y) in enumerate(zip(xs.flatten(), ys.flatten())):
        nzl = mi.load_dict({
            "type": "cylinder",
            "radius": nozzle_rod_radius_mm,
            "p0": [x, y, top_start],
            "p1": [x, y, bottom_z],
            "material": nozzle_material_dict,
        })
        nozzle_pieces.append( MitsubaNozzleShape(f"nozzle_rod_{nzr_i}",nzl))
    return nozzle_pieces

def render_ray_based_properties(
    scene, 
    sensor, 
    structure_labels = True, 
    oxide_labels = True
):
    size = sensor.film().crop_size()
    width, height = int(size.x), int(size.y)

    idx = dr.arange(mi.UInt32, width * height)

    x = (mi.Float(idx % width) + 0.5) / width
    y = (mi.Float(idx // width) + 0.5) / height

    rays, _ = sensor.sample_ray(
        time=0.0,
        sample1=0.0,
        sample2=mi.Point2f(x, y),
        sample3=mi.Point2f(0.5, 0.5),
    )

    si = scene.ray_intersect(rays)
    valid = si.is_valid()

    structure = None
    if structure_labels:
        # these are extracted using ray intersecting shapes/meshes
        indices = dr.reinterpret_array(mi.UInt32, si.shape)
        indices = dr.select(valid, indices, 0)
        structure=np.asarray(indices).reshape(height, width)

    oxides = None
    if oxide_labels:
        has_oxide = si.shape.has_attribute(MitsubaFuelRodShape.OXIDE_ATTRIBUTE_NAME, valid)
        active = valid & has_oxide
        values = si.shape.eval_attribute_1(
            MitsubaFuelRodShape.OXIDE_ATTRIBUTE_NAME,
            si, 
            active
        )

        values = dr.select(active, values, 0.0)
        oxides = np.asarray(values).reshape(height,width)

    return structure, oxides

       
def read_parts_by_prefix(
    shape_index_img,
    scene_name_to_obj_mapping: dict[str, int],
    shape_names: list[str],
):

    if len(shape_names) == 0:
        return {}

    univals = set(np.unique(shape_index_img))
    obj_masks = {}
    for shape_name in shape_names:
        obj_id = scene_name_to_obj_mapping.get(shape_name)
        if obj_id is None:
            continue
        if obj_id in univals:
            obj_masks[shape_name] = shape_index_img == obj_id
    return obj_masks

def clean_grid_mask(mask, fill_mask=True, take_largest=True):
    mask = np.uint8(mask)

    if take_largest:
        n, arr, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n ==0:
            # there is grid present
            return mask
        areas = stats[1:, cv2.CC_STAT_AREA]
        main_grid_part = np.argmax(areas) + 1

        mask = arr == main_grid_part

    if fill_mask:
        mask = binary_fill_holes(mask)

    return mask

def read_shape_based_masks(
    shape_index_img,
    scene_shapes: list[mi.Shape],
    rod_shape_names: list[str] = [],
    grid_shape_names: list[str] = [],
    nozzle_shape_names: list[str] = [],
    remove_nozzle_from_rod_area = True,
) -> NfaShapeLabels:
    shape_mapping = {
        shape.id(): int(dr.reinterpret_array(mi.UInt32, mi.ShapePtr(shape))[0])
        for shape in scene_shapes
    }
    grid_masks = read_parts_by_prefix(
        shape_index_img, shape_mapping, grid_shape_names
    )
    grid_masks_clean = {k: clean_grid_mask(v) for k, v in grid_masks.items()}


    
    rod_masks = read_parts_by_prefix(
        shape_index_img, shape_mapping, rod_shape_names
    )

    merged_grid = np.sum(list(grid_masks_clean.values()),axis=0)
    rod_masks_clean = {
        k: (np.logical_and(v, (1 - merged_grid))) for k, v in rod_masks.items()
    }
    
    nozzle_masks = read_parts_by_prefix(
        shape_index_img, shape_mapping, nozzle_shape_names
    )

    nozzle_single = np.sum(list(nozzle_masks.values()),axis=0)
    nozzle_merged = {}
    if len(nozzle_masks) >0 and len(rod_masks_clean) >0 and remove_nozzle_from_rod_area:
        merged_rods = np.sum(list(rod_masks_clean.values()),axis =0)
        rods_y0,rods_y1,*_ = bbox(merged_rods)
        nozzle_single[rods_y0:rods_y1] = 0
        nozzle_merged['nozzle_merged'] = nozzle_single

    return NfaShapeLabels(
        rod_masks_dict=rod_masks_clean,
        grid_masks_dict=grid_masks_clean,
        nozzle_masks_dict=nozzle_merged,
    )



def render_frame(
    main_camera_def:MitsubaSensorDefinition,
    scene:mi.Scene,
    spp = 32,
    denoise=False,
    structure_labels = False,
    oxide_labels = False,
    medium = None,
    seed = None,
    lbl_rod_names = [],
    lbl_grid_names = [],
    lbl_nozzle_names= [],
    ) -> RenderResult:
        # Sensor preparating
        # ensure that box is used as it is better suited for labels
        label_sensor = main_camera_def.to_mitsuba_object(filter_type = 'box')

        if denoise and medium is not None:
            # box is better suited for denoising purposes
            beauty_sensor = main_camera_def.to_mitsuba_object(
                filter_type = 'box', 
                medium = medium.content
            )
        elif denoise:
            beauty_sensor = main_camera_def.to_mitsuba_object(
                filter_type = 'box', 
            )
        elif medium is not None:
            beauty_sensor = main_camera_def.to_mitsuba_object(
                medium = medium.content
            )
        else:
            beauty_sensor = main_camera_def.to_mitsuba_object() 

        # Rendering
        if seed is not None:
            rendered_rgba = mi.render(scene, spp=spp, sensor=beauty_sensor,seed = seed)
        else:
            rendered_rgba = mi.render(scene, spp=spp, sensor=beauty_sensor)

        raw_rgba = dr.clip(rendered_rgba, 0, 1)
        raw_gray = dr.mean(raw_rgba[:, :, :3], axis=2)

        label_instances = None
        oxide_mask = None
        if structure_labels or oxide_labels :
            structure_vals,oxide_mask = render_ray_based_properties(
                scene, 
                label_sensor, 
                structure_labels, 
                oxide_labels
            )
            label_instances = read_shape_based_masks(
                structure_vals,
                scene.shapes(),
                rod_shape_names=lbl_rod_names,
                grid_shape_names=lbl_grid_names,
                nozzle_shape_names=lbl_nozzle_names,
            ) 

            # clean out parts not lying on rods
            # this could happen when a grid has holes
            merged_rods = np.sum(list(label_instances.rod_masks_dict.values()),axis=0)
            oxide_mask = np.logical_and(merged_rods,oxide_mask)

        denoised_rgba = None
        denoised_gray = None
        # this would be a problem to reinstantiate denoiser if 
        # this method is used for frame rendering
        if denoise:
            res_x = main_camera_def.res_x
            res_y = main_camera_def.res_y
            denoiser = mi.OptixDenoiser(
                input_size=[res_x, res_y], albedo=False, normals=False, temporal=False
            )
            denoised_rgba = dr.clip(denoiser(rendered_rgba), 0, 1)
            denoised_gray = dr.mean(denoised_rgba[:, :, :3], axis=2)

        return RenderResult(
            raw_rgba=srgb_bitmap(raw_rgba),
            raw_gray=srgb_bitmap(raw_gray),
            denoised_rgba=srgb_bitmap(denoised_rgba),
            denoised_gray=srgb_bitmap(denoised_gray),
            render_scene=scene,
            label_shape_instances=label_instances,
            label_oxide=oxide_mask,
        )

def construct_rod_objects(
    nfa_spec:ss.NfaSpec, 
    rod_no_texture_material:mi.Object,
    face_num:int,
    krng:sv.KeyedRNG,
    *keys,
)->list[MitsubaFuelRodShape]:
    
    oxide_spots_spec = None
    rods_material_spec = nfa_spec.rods_material_spec
    if isinstance(rods_material_spec, ss.MaterialOxidizedConductorSpec):
        oxide_spots_spec = rods_material_spec.oxide_spots_spec


    rods_bundle = nfa_spec.rods_bundle

    main_face_rods_ids_arr = rods_bundle.face_rod_indices[face_num]
    main_face_rods_ids = np.zeros(rods_bundle.rod_count,dtype=bool)
    main_face_rods_ids[main_face_rods_ids_arr] = True
    rods_objects = []
    
    front_row_rods_spec = rods_bundle.rods_specs[main_face_rods_ids]
    if oxide_spots_spec is not None:
        noise_seed = krng.uint32("noise_seed", *keys) // 2
        
        spot_texture_generator = ox.OxideSpotTextureGenerator(
            cylinder_noise=ox.CylinderNoise(ox.perlin_noise_gen(noise_seed)),
        )
        for i,row_spec in enumerate(front_row_rods_spec):
            rcx, rcy,_ = row_spec.xyz
            rod_radius = row_spec.radius
            rod_height = row_spec.height

            rod_key = f'front_row_rod_textrue_{i}'
            texture_result = spot_texture_generator.generate(
                rcx,
                rcy,
                rod_radius,
                rod_height,
                krng,
                rod_key,
                "texture",
                *keys,
                noise_texture_zoom=oxide_spots_spec.noise_texture_zoom,
                min_oxide_size_px=oxide_spots_spec.min_oxide_size_px,
                max_oxide_size_px=oxide_spots_spec.max_oxide_size_px,
                oxide_spots_coverage_threshold=oxide_spots_spec.oxide_spots_coverage,
                poisson_disk_radius=oxide_spots_spec.poisson_disk_radius,
            )

            oxide_mask = texture_result.oxide_mask
            # ignore too small sigma as it results in artifacts
            if oxide_spots_spec.blur_sigma > 1:
                oxide_mask = ndi.gaussian_filter(
                    oxide_mask, sigma=oxide_spots_spec.blur_sigma
                )

            rod_material_weight = (
                (oxide_mask[:, :, None]) * oxide_spots_spec.opacity
            )
            texture_obj =mi.load_dict({
                "type": "bitmap",
                "data": mi.TensorXf(rod_material_weight),
                "raw": True,
                "filter_type": "nearest",
                "wrap_mode": "repeat",
            })
            rod_obj = MitsubaFuelRodShape.from_specification(
                rod_key,
                row_spec,
                rod_no_texture_material,
                rod_texture = texture_obj,
                is_front_row = True
            )
            rods_objects.append(rod_obj)
    else:
        for i,rod_spec in enumerate(front_row_rods_spec):
            rod_obj = MitsubaFuelRodShape.from_specification(
                f'front_row_rod_no_texture_{i}',
                rod_spec,
                rod_no_texture_material ,
                is_front_row = True
            )
            rods_objects.append(rod_obj)

    # create rest of the rods here
    
    back_row_rods_spec = rods_bundle.rods_specs[~main_face_rods_ids]
    for i,rod_spec in enumerate(back_row_rods_spec):
        rod_obj = MitsubaFuelRodShape.from_specification(
            f'rod_no_texture_{i}',
            rod_spec,
            rod_no_texture_material 
        )
        rods_objects.append(rod_obj)
    return rods_objects

