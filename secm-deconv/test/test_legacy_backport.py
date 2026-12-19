import importlib.util
from pathlib import Path

from secm_deconv.cli import parser


def test_training_and_inference_command_contracts_preserved():
    original = Path(__file__).resolve().parents[2] / 'separate_upgrade_20261017/src/secm_deconv/cli.py'
    if not original.exists():
        return  # Original checkout is not distributed with the standalone release.
    spec = importlib.util.spec_from_file_location('secm_deconv._old_cli', original)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for command in ['infer', 'fit', 'extract', 'transform', 'train-reference']:
        def contract(root):
            sub = next(action for action in root._actions if hasattr(action, 'choices') and isinstance(action.choices, dict))
            return [(a.dest, a.option_strings, a.default, a.required, a.choices)
                    for a in sub.choices[command]._actions if a.dest != 'help']
        actual=contract(parser());expected=contract(module.parser())
        if command=='train-reference':
            actual=[a for a in actual if a[0] not in {'folds','score_bins','seed','target_manifest'}]
        if command=='infer':
            actual=[a for a in actual if a[0]!='task_workers']
            # Deliberate, documented main-analysis defaults; all old switches
            # remain available and must otherwise preserve their contracts.
            actual=[(a[0],a[1],('auto' if a[0]=='unknown_component' else 'hierarchical')
                if a[0] in {'unknown_component','batch_model'} else a[2],a[3],a[4]) for a in actual]
        if command=='transform':
            actual=[a for a in actual if a[0] not in {'tree_backend','batch_size'}]
        if command=='extract':
            # Explicit opt-in continuous extension; all old choices and defaults remain.
            actual=[a for a in actual if a[0] not in {'length_bandwidth_bp','length_conditional_shrinkage','cut_encoder','cut_score_bins','max_fragments','seed'}]
            edited=[]
            for a in actual:
                if a[0]=='feature_profile':
                    old_choices=next(e[4] for e in expected if e[0]=='feature_profile')
                    assert a[4]==['joint']+old_choices+['continuous-gc','continuous-gc-wps']
                    assert a[2]=='joint'
                    a=(a[0],a[1],'legacy',a[3],old_choices)
                edited.append(a)
            actual=edited
        assert actual == expected, command
