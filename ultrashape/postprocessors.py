# ==============================================================================
# Original work Copyright (c) 2025 Tencent.
# Modified work Copyright (c) 2025 UltraShape Team.
# 
# Modified by UltraShape on 2025.12.25
# ==============================================================================

# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.

import os
import tempfile
from typing import Union

import numpy as np
import torch
import trimesh

from .models.autoencoders import Latent2MeshOutput
from .utils import synchronize_timer


def load_mesh(path) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force='mesh', process=False)
    if isinstance(mesh, trimesh.Scene):
        parts = list(mesh.geometry.values())
        mesh = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
    return mesh


def reduce_face(mesh: trimesh.Trimesh, max_facenum: int = 200000) -> trimesh.Trimesh:
    if len(mesh.faces) <= max_facenum:
        return mesh
    return mesh.simplify_quadric_decimation(max_facenum)


def remove_floater(mesh: trimesh.Trimesh, nbfaceratio: float = 0.005) -> trimesh.Trimesh:
    components = mesh.split(only_watertight=False)
    if len(components) <= 1:
        return mesh
    total_faces = sum(len(c.faces) for c in components)
    threshold = total_faces * nbfaceratio
    kept = [c for c in components if len(c.faces) >= threshold]
    if not kept:
        return mesh
    return trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0]


def import_mesh(mesh: Union[trimesh.Trimesh, Latent2MeshOutput, str]) -> trimesh.Trimesh:
    if isinstance(mesh, str):
        return load_mesh(mesh)
    if isinstance(mesh, Latent2MeshOutput):
        return trimesh.Trimesh(vertices=mesh.mesh_v, faces=mesh.mesh_f, process=False)
    if isinstance(mesh, trimesh.Scene):
        parts = list(mesh.geometry.values())
        return trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
    return mesh


def export_mesh(original_input, processed: trimesh.Trimesh):
    if isinstance(original_input, Latent2MeshOutput):
        out = Latent2MeshOutput()
        out.mesh_v = np.array(processed.vertices)
        out.mesh_f = np.array(processed.faces)
        return out
    return processed


class FaceReducer:
    @synchronize_timer('FaceReducer')
    def __call__(
        self,
        mesh: Union[trimesh.Trimesh, Latent2MeshOutput, str],
        max_facenum: int = 40000
    ) -> Union[trimesh.Trimesh, Latent2MeshOutput]:
        ms = import_mesh(mesh)
        ms = reduce_face(ms, max_facenum=max_facenum)
        return export_mesh(mesh, ms)


class FloaterRemover:
    @synchronize_timer('FloaterRemover')
    def __call__(
        self,
        mesh: Union[trimesh.Trimesh, Latent2MeshOutput, str],
    ) -> Union[trimesh.Trimesh, Latent2MeshOutput]:
        ms = import_mesh(mesh)
        ms = remove_floater(ms)
        return export_mesh(mesh, ms)


class DegenerateFaceRemover:
    @synchronize_timer('DegenerateFaceRemover')
    def __call__(
        self,
        mesh: Union[trimesh.Trimesh, Latent2MeshOutput, str],
    ) -> Union[trimesh.Trimesh, Latent2MeshOutput]:
        ms = import_mesh(mesh)
        # Re-process through trimesh to remove degenerate/duplicate faces
        ms = trimesh.Trimesh(vertices=ms.vertices, faces=ms.faces, process=True)
        return export_mesh(mesh, ms)


def mesh_normalize(mesh):
    """
    Normalize mesh vertices to sphere
    """
    scale_factor = 1.2
    vtx_pos = np.asarray(mesh.vertices)
    max_bb = (vtx_pos - 0).max(0)[0]
    min_bb = (vtx_pos - 0).min(0)[0]

    center = (max_bb + min_bb) / 2

    scale = torch.norm(torch.tensor(vtx_pos - center, dtype=torch.float32), dim=1).max() * 2.0

    vtx_pos = (vtx_pos - center) * (scale_factor / float(scale))
    mesh.vertices = vtx_pos

    return mesh


class MeshSimplifier:
    def __init__(self, executable: str = None):
        if executable is None:
            CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
            executable = os.path.join(CURRENT_DIR, "mesh_simplifier.bin")
        self.executable = executable

    @synchronize_timer('MeshSimplifier')
    def __call__(
        self,
        mesh: Union[trimesh.Trimesh],
    ) -> Union[trimesh.Trimesh]:
        with tempfile.NamedTemporaryFile(suffix='.obj', delete=False) as temp_input:
            with tempfile.NamedTemporaryFile(suffix='.obj', delete=False) as temp_output:
                mesh.export(temp_input.name)
                os.system(f'{self.executable} {temp_input.name} {temp_output.name}')
                ms = trimesh.load(temp_output.name, process=False)
                if isinstance(ms, trimesh.Scene):
                    combined_mesh = trimesh.Trimesh()
                    for geom in ms.geometry.values():
                        combined_mesh = trimesh.util.concatenate([combined_mesh, geom])
                    ms = combined_mesh
                ms = mesh_normalize(ms)
                return ms
