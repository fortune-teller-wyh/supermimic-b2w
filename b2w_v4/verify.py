"""Scenario-specific checks on full trajectories, independent of video selection."""
import json
import sys
from pathlib import Path
import numpy as np
from .scenes import scenes


def verify(folder):
    metrics = json.loads((folder/'results.json').read_text())
    assert set(metrics)==set(scenes())
    for name,m in metrics.items():
        with np.load(folder/(name+'.npz')) as tr:
            assert all(np.isfinite(tr[key]).all() for key in tr.files),name
            assert len(tr['p'])==len(scenes()[name][2])-1,name
            assert m['min_height_m']>.30 and m['peak_tilt_deg']<30 and tr['wb'].min()>=.45,name
            if name=='flat_fwd_bwd':
                assert max(m['max_alignment_cm'])<2 and tr['speed'].min()<-.5 and tr['speed'].max()>.6,name
            elif name=='slalom':
                assert tr['yaw'].min()<-30 and tr['yaw'].max()>30 and abs(m['heading_deg'])<3,name
                assert m['final_x']>7 and abs(m['final_y'])<.6,name
            elif name.startswith(('route_','pivot_')):
                assert m['turn_drift_cm']<15 and m['turn_error_deg']<3 and m['last_second_yaw_range_deg']<.2,name
                if name=='pivot_switch':
                    assert abs(m['before_reverse_deg']-180)<3,name
                if name.startswith('route_'):
                    assert max(m['switch_speed_mps'])<.05 and min(m['approach_m'],m['departure_m'])>1.8,name
                    assert abs(m['heading_deg']-int(name.split('_')[1]))<3,name
                    assert (m['final_y']>1.8 if name=='route_90' else np.hypot(m['final_x'],m['final_y'])<.3),name
            else:
                assert m['last_edge_margin_m']>0 and abs(m['final_y'])<1.,name
    return metrics

if __name__=='__main__':
    for arg in sys.argv[1:]:
        res=verify(Path(arg))
        print(arg,len(res),'passed, min wb',min(v['min_wheelbase_m'] for v in res.values()))
