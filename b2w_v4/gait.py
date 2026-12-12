"""Symmetric periodic feedback policy for flat-ground in-place rotation, 50 Hz."""
import math
import numpy as np

# mean, exploration std, lower and upper bounds. Joint targets in radians, wheel targets in rad/s.
PARAMS = {
    'frequency': (1.85,.22,1.35,2.95),
    'hip_bias': (-.127,.021,-.19,-.07),
    'thigh_bias': (-.004,.046,-.14,.10),
    'calf_bias': (.30,.04,.20,.42),
    'front_thigh': (0,.04,-.095,.095),
    'front_calf': (0,.023,-.07,.07),
    'hip_load': (.165,.045,.055,.24),
    'hip_lead': (.00,.035,-.11,.11),
    'sweep': (-.025,.065,-.24,.04),
    'sweep_lead': (.02,.042,-.13,.15),
    'thigh_lift': (.065,.067,-.12,.29),
    'thigh_lead': (0,.032,-.12,.12),
    'calf_lift': (-.515,.095,-.88,-.28),
    'calf_lead': (-.025,.050,-.22,.14),
    'calf_double_sin': (0,.028,-.12,.12),
    'calf_double_cos': (0,.030,-.12,.12),
    'wheel_drive': (5.4,2.6,.5,15),
    'wheel_load': (-1.0,2.5,-10,10),
    'wheel_lead': (0,2,-8,8),
    'yaw_damping': (4,2,0,16),
    'yaw_gain': (3,1,1,7),
    'center_gain': (16,6,5,45),
    'thigh_trim': (0,.04,-.13,.13),
    'calf_trim': (0,.03,-.12,.09),
    'hip_trim': (0,.02,-.08,.08),
    'pitch': (1.0,.4,0,2.5),
    'roll': (1.65,.5,.5,3.5),
    'stiff': (1.35,.36,.65,2.3),
    'hip_stiff': (1.,.32,.3,1.7),
    'hip_roll': (-.6,.5,-2.0,1.2),
    'hip_center': (.45,.35,0.,1.5),
    'yaw_hip': (.14,.07,0,.60),
    'roll_d': (.105,.045,0,.26),
    'pitch_d': (.095,.04,0,.25),
    'z_d': (.25,.12,0,.65),
    'drive_d': (4.,2.,0.,12.),
    'lateral_d': (.16,.085,-.12,.45),
    'sweep_sin2': (0.,.038,-.11,.11),
    'sweep_cos2': (0.,.038,-.11,.11),
}

def step(xp, params, axes, state, rate, angle, yaw_speed, xy_body, tilt, q, vb, wb):
    """Input angles and rate are relative to the start. No future command or end angle is used."""
    k = dict(zip(PARAMS, params.T))
    side, end = axes
    phase, ref, envelope = state
    error = ref - angle
    u = xp.clip(rate + xp.clip(k['yaw_gain'] * error,-.17,.17), -1.05, 1.05)
    gate = xp.clip((xp.abs(u)-.055) / .40, 0., 1.)
    envelope = envelope + xp.clip(gate - envelope, -.070, .070)
    w = xp.clip(u / .75, -1.2, 1.2)
    sin = xp.sin(phase)
    cos = xp.cos(phase)
    s = side * end * sin[:, None]
    c = side * end * cos[:, None]
    def col(key):
        return k[key][:, None]
    a = envelope[:, None]
    hip = side * (col('hip_bias') + a * (col('hip_trim') + col('hip_load') * s + col('hip_lead') * c))
    hip = hip + end * w[:, None] * (col('sweep') * c + col('sweep_lead') * s + col('sweep_sin2')*2*s*c + col('sweep_cos2')*(c*c-s*s))
    hip = hip - col('hip_stiff')*q[:,:4] + col('hip_roll')*tilt[:,1:2] + col('hip_center')*xy_body[:,1:2]
    hip = hip + end*xp.clip(col('yaw_hip')*(yaw_speed-u)[:,None],-.085,.085) + col('lateral_d')*vb[:,1:2]
    thigh = col('thigh_bias') + end * col('front_thigh') + a * (col('thigh_trim') + col('thigh_lift') * s + col('thigh_lead') * c)
    calf = col('calf_bias') + end * col('front_calf') + a * (col('calf_trim') + col('calf_lift') * s + col('calf_lead') * c
        + col('calf_double_sin') * (2*s*c) + col('calf_double_cos') * (c*c-s*s))
    calf = calf - col('roll') * side * tilt[:, 1:2] - col('pitch') * end * tilt[:, 0:1]
    calf = calf - col('roll_d')*side*wb[:,0:1] + col('pitch_d')*end*wb[:,1:2] - col('z_d')*vb[:,2:3]
    thigh = thigh - col('stiff')*(q[:,4:8]+.5*q[:,8:12]-.05)
    wheel = -side * (w[:, None] * (col('wheel_drive') + col('wheel_load')*s + col('wheel_lead')*c)
                     + col('yaw_damping') * (u-yaw_speed)[:, None])
    wheel = wheel - xp.clip(col('center_gain') * xy_body[:, 0:1] + col('drive_d')*vb[:,0:1], -3., 3.)
    actions = xp.concatenate((hip/.12, thigh/.38, calf/.38, wheel/12), axis=1)
    return xp.clip(actions,-3.,3.), (phase + (math.tau*.02)*k['frequency'], ref+.02*rate, envelope)
