"""Task lists of the simulation benchmarks."""
from __future__ import annotations

RLBENCH_TASKS = [
    "close_jar",
    "reach_and_drag",
    "insert_onto_square_peg",
    "meat_off_grill",
    "open_drawer",
    "place_cups",
    "place_wine_at_rack_location",
    "push_buttons",
    "put_groceries_in_cupboard",
    "put_item_in_drawer",
    "put_money_in_safe",
    "light_bulb_in",
    "slide_block_to_color_target",
    "place_shape_in_shape_sorter",
    "stack_blocks",
    "stack_cups",
    "sweep_to_dustpan_of_size",
    "turn_tap",
]

COLOSSEUM_TASKS = [
    "basketball_in_hoop",
    "close_box",
    "close_laptop_lid",
    "empty_dishwasher",
    "get_ice_from_fridge",
    "hockey",
    "insert_onto_square_peg",
    "meat_on_grill",
    "move_hanger",
    "open_drawer",
    "place_wine_at_rack_location",
    "put_money_in_safe",
    "reach_and_drag",
    "scoop_with_spatula",
    "setup_chess",
    "slide_block_to_target",
    "stack_cups",
    "straighten_rope",
    "turn_oven_on",
    "wipe_desk",
]


# COLOSSEUM variations without test episodes for each task in the benchmark split.
# Missing directories for all other pairs indicate incomplete evaluation data.
COLOSSEUM_UNDEFINED = {
    "basketball_in_hoop": {5},
    "close_box": {3, 4, 5, 7},
    "close_laptop_lid": {3, 4, 5, 7},
    "empty_dishwasher": {4},
    "get_ice_from_fridge": {5},
    "hockey": {4},
    "insert_onto_square_peg": {4},
    "meat_on_grill": {4, 5, 7},
    "move_hanger": {4, 5, 6, 7},
    "open_drawer": {3, 4, 5, 7},
    "place_wine_at_rack_location": {4},
    "put_money_in_safe": {7},
    "setup_chess": {5, 7},
    "slide_block_to_target": {3, 5, 6, 7},
    "stack_cups": {3, 5, 7},
    "straighten_rope": {3, 5, 6, 7},
    "turn_oven_on": {3, 4, 5, 7},
    "wipe_desk": {5, 7},
}


def resolve_tasks(spec: str) -> list[str]:
    if spec in ("rlbench18", "all"):
        return list(RLBENCH_TASKS)
    if spec == "colosseum":
        return list(COLOSSEUM_TASKS)
    return [task.strip() for task in spec.split(",") if task.strip()]
