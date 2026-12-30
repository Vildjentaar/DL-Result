"""Create custom lead/rhythm tones from the existing Ample state, without an editor."""
import json
from pathlib import Path
import dawdreamer as daw

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT/'config.json').read_text())
PLUGIN = CONFIG['instruments']['ample']['plugin']
BASE = ROOT/'states'/'ample.state'
# Keep the user's working routing/effect toggles. Changing the global FX bypass
# through this plugin build's host API terminated the process during setup.
COMMON = {}
TONES = {
    'ample_lead': dict(COMMON, **{
        'AMP-Double-Ch3-Gain':7.0, 'AMP-Double-Ch3-Mid':6.5,
        'AMP-Double-Ch3-Bass':4.0, 'AMP-Double-Ch3-Treble':5.5,
        'AMP-Double-Ch3-Presence':5.0}),
    'ample_rhythm': dict(COMMON, **{
        'AMP-Double-Ch3-Gain':6.5, 'AMP-Double-Ch3-Mid':4.5,
        'AMP-Double-Ch3-Bass':5.5, 'AMP-Double-Ch3-Treble':6.0,
        'AMP-Double-Ch3-Presence':5.0})}


def main():
    report = {}
    for role, targets in TONES.items():
        print('Building',role,flush=True)
        engine = daw.RenderEngine(48000,512)
        proc = engine.make_plugin_processor(role,PLUGIN)
        assert proc.load_state(str(BASE)) is not False
        indexes = {p['name']:p['index'] for p in proc.get_parameters_description()}
        patch = {}
        for name, target in targets.items():
            print('Setting',name,flush=True)
            ranges = proc.get_parameter_range(indexes[name],search_steps=1001,convert=False)
            if isinstance(target,str):
                candidates = [(bounds[0]+bounds[1])/2 for bounds,text in ranges.items() if text==target]
                if not candidates:
                    raise ValueError(f'No value {target} for {name}')
                value = candidates[0]
            else:
                bounds,text = min(ranges.items(),key=lambda item:abs(float(item[1])-target))
                value = bounds[0]
            patch[name] = value
            proc.set_parameter(indexes[name],value)
        state = ROOT/'states'/(role+'.state')
        assert proc.save_state(str(state)) is not False
        # Validate restoration once, including every requested tone control.
        assert proc.load_state(str(state)) is not False
        restored = {p['name']:p['text'] for p in proc.get_parameters_description()}
        for name,target in targets.items():
            actual = restored[name]
            if isinstance(target,str):
                assert actual==target,(name,target,actual)
            else:
                assert abs(float(actual)-target)<=.05,(name,target,actual)
        report[role] = dict(state=str(state),targets=targets,normalized_patch=patch,
                            restored_values={name:restored[name] for name in targets},status='passed')
        del proc,engine
    (ROOT/'tone_states.report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:dict(status=v['status'],controls=len(v['targets'])) for k,v in report.items()}))


if __name__=='__main__':
    main()
