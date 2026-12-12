"""Flat maneuvers and two calibrated sets of heightfields. All commands in SI."""
import numpy as np
from tools import sim2sim_mujoco as sm
from tools.pivot_control import pivot_checks


def route(degrees):
    approach = sm._ramp_segment(215, .55, [(.3,0,0),(1.1,.75,0),(3.0,.75,0),(3.8,0,0)])
    spin = pivot_checks(.55,.02)[1][1] if degrees==90 else pivot_checks(.55,.02)[2][1]
    if degrees==180:
        spin = spin[:np.flatnonzero(spin[:,2]<0)[0]-20]
    else:
        spin = spin[:-95]
    depart = sm._ramp_segment(235,.55,[(.4,0,0),(1.2,.7,0),(3.5,.7,0),(4.3,0,0)])
    return np.concatenate((approach,spin,depart)), (len(approach),len(approach)+len(spin))


def scenes():
    result = {}
    for suite in ('eval_b2w','playground_diversity'):
        for name,cmd in sm.build_eval_commands(suite,.55):
            if name=='asym_gravel':
                cmd = np.vstack((cmd,np.repeat(cmd[-1:],235,axis=0)))
            if suite=='playground_diversity':
                cmd = np.vstack((cmd,np.repeat(cmd[-1:],{'steps_updown':230,'gravel_ramp_9deg':300,
                    'discrete_bumps':150,'double_oblique_curbs':150,'compound_waves_bumps':130}[name],axis=0)))
            result[name] = (suite,name,cmd,(0,len(cmd)) if name=='pivot_360' else (0,0))
    for name,cmd in pivot_checks(.55,.02):
        result[name] = ('eval_b2w','pivot_360',cmd,(0,len(cmd)))
    for angle in (90,180):
        cmd,interval = route(angle)
        result[f'route_{angle}'] = ('eval_b2w','flat_fwd_bwd',cmd,interval)
    t = np.arange(651)*.02
    cmd = sm._ramp_segment(len(t),.55,[(.25,0,0),(1.2,.8,0),(11.8,.8,0),(12.75,0,0)])
    cmd[:,2] = np.where((t>1.25)&(t<11.25),.53*np.sin((t-1.25)*2*np.pi/5)*np.where(t<6.25,1,-1),0)
    result['slalom'] = ('eval_b2w','flat_fwd_bwd',cmd,(0,0))
    return result
