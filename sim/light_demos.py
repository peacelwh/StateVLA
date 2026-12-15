"""Load the reset metadata of stored demonstrations for closed-loop evaluation.

The simulator uses the selected episode's random seed and variation at reset.
Policy observations come from live cameras, so the loader omits stored images.
"""
from __future__ import annotations

import importlib
import os
import pickle
from os.path import exists, join

import numpy as np

_LOW_DIM_FIELDS = (  # (Observation attribute, ObservationConfig flag): cleared as the stock loaders do
    ("joint_velocities", "joint_velocities"),
    ("joint_positions", "joint_positions"),
    ("joint_forces", "joint_forces"),
    ("gripper_open", "gripper_open"),
    ("gripper_pose", "gripper_pose"),
    ("gripper_joint_positions", "gripper_joint_positions"),
    ("gripper_touch_forces", "gripper_touch_forces"),
    ("task_low_dim_state", "task_low_dim_state"),
)


def get_stored_demos(amount, image_paths, dataset_root, variation_number, task_name, obs_config,
                     random_selection=True, from_episode_number=0):
    from natsort import natsorted
    from rlbench.backend.const import (EPISODES_FOLDER, LOW_DIM_PICKLE, VARIATION_DESCRIPTIONS, VARIATION_NUMBER,
                                       VARIATIONS_ALL_FOLDER, VARIATIONS_FOLDER)

    task_root = join(dataset_root, task_name)
    if not exists(task_root):
        raise RuntimeError("Can't find the demos for %s at: %s" % (task_name, task_root))
    if variation_number == -1:
        examples_path = join(task_root, VARIATIONS_ALL_FOLDER, EPISODES_FOLDER)
    else:
        examples_path = join(task_root, VARIATIONS_FOLDER % variation_number, EPISODES_FOLDER)
    examples = [e for e in os.listdir(examples_path) if ".DS_Store" not in e]
    if amount == -1:
        amount = len(examples)
    if amount > len(examples):
        raise RuntimeError("You asked for %d examples, but only %d were available." % (amount, len(examples)))
    if random_selection:
        selected = np.random.choice(examples, amount, replace=False)
    else:
        selected = natsorted(examples)[from_episode_number:from_episode_number + amount]
    demos = []
    for example in selected:
        path = join(examples_path, example)
        with open(join(path, LOW_DIM_PICKLE), "rb") as handle:
            obs = pickle.load(handle)
        if variation_number == -1:
            with open(join(path, VARIATION_NUMBER), "rb") as handle:
                obs.variation_number = pickle.load(handle)
        else:
            obs.variation_number = variation_number
        descriptions_file = join(path, VARIATION_DESCRIPTIONS)
        if exists(descriptions_file):
            with open(descriptions_file, "rb") as handle:
                descriptions = pickle.load(handle)
        else:
            descriptions = ["unknown task description"]
        for i in range(len(obs)):
            obs[i].misc["descriptions"] = descriptions
            for field, flag in _LOW_DIM_FIELDS:
                if not getattr(obs_config, flag):
                    setattr(obs[i], field, None)
        demos.append(obs)
    return demos


def install(modules=("rlbench.utils",)) -> list:
    """Replace get_stored_demos in the given (already importable) modules."""
    patched = []
    for name in modules:
        module = importlib.import_module(name)
        module.get_stored_demos = get_stored_demos
        patched.append(name)
    print(f"[eval] stored demos are read without their images: {', '.join(patched)}", flush=True)
    return patched
