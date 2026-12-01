"""Gamma-0.995 version of the frozen width-512 learned-V target controls.

Only the discount and run identity change. The A/B update and diagnostic
implementations are shared with the gamma-0.999 experiment.
"""
from pathlib import Path

from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_learned_v_target_core_v1 as parent


ENVIRONMENTS = parent.ENVIRONMENTS
RECIPES = ('g995_w512_v_data', 'g995_w512_v_flow9')
create = parent.create
make_scan = parent.make_scan
actor_metadata = parent.actor_metadata
export_actor = parent.export_actor
make_actor_policy = parent.make_actor_policy
make_teacher_policy = parent.make_teacher_policy
return_bounds = parent.return_bounds
lean = parent.lean
probe_summary = parent.probe_summary


def _parent_recipe(recipe):
    if recipe not in RECIPES:
        raise ValueError(recipe)
    return recipe.replace('g995_', 'g999_', 1)


def config_for(environment, recipe):
    _parent_recipe(recipe)
    cfg = parent.reference.config_for(environment, 'g995_w512_n9')
    cfg['onestep_specification'].update(
        name=recipe,
        backup_kind='learned_v_from_data' if recipe.endswith('data') else 'learned_v_from_flow9',
        value_teacher_actions=1 if recipe.endswith('data') else 9,
    )
    cfg['backup_kind'] = cfg['onestep_specification']['backup_kind']
    assert cfg['discount'] == .995
    return cfg


def build_update(recipe, bounds):
    return parent.build_update(_parent_recipe(recipe), bounds)


def make_probe(recipe, bounds):
    return parent.make_probe(_parent_recipe(recipe), bounds)


def source_paths():
    folder = Path(__file__).resolve().parent
    return [folder / name for name in (
        'feq_learned_v_target_g995_core_v1.py',
        'train_feq_learned_v_target_g995_v1.py',
        'evaluate_feq_learned_v_target_g995_v1.py',
        'manage_feq_learned_v_target_g995_v1.py',
    )] + parent.source_paths()
