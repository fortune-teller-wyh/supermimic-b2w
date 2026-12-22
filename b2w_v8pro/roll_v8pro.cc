// SuperMimic B2-W v8PRO 500 Hz Real2Sim Analytical Teacher Engine (b2w_v8pro/roll_v8pro.cc).
// Fixes over V4.4 roll.cc & RC7 roll_500hz.cc:
//   1. 500 Hz (10 x 2 ms) lookahead with deployment wheel_kd (10.0 N*m*s/rad).
//   2. Straight-line zero-stepping gate: suppresses 3.56 Hz rhythmic micro-stepping when |rate| <= 0.04,
//      engaging diagonal leg stepping smoothly only during turns or large (>0.16 rad) heading disturbances.
//   3. Kinematic vs torque-feedback wheel decoupling (tau_div) + smooth Coulomb stiction feedforward
//      + anti-windup integral compensation for accurate 0.08-0.94 m/s tracking under 4-6 N*m stiction.
//   4. Safe zero-speed / ultra-low-speed skid-stride turning (|speed| -> 0, |rate| > 0) for teleop transitions.
#include <mujoco/mujoco.h>
#include <cmath>
#include <algorithm>
using namespace std;

static inline double clip(double x, double a, double b) { return min(max(x, a), b); }
static inline double smooth(double x) {
    x = clip(x, 0.0, 1.0);
    return x * x * x * (10.0 + x * (6.0 * x - 15.0));
}

struct State {
    double phase = 0, ref = 0, amp = 0, integ = 0, lat = 0, prev_v = 0;
};

static double mount_v(const mjData *d) {
    auto R = d->xmat + 9, v = d->qvel;
    return v[2] + .1198 * (R[6] * v[4] - R[7] * v[3]) + .1635 * (R[7] * v[5] - R[8] * v[4]);
}

static void advance_500hz(const mjModel *m, mjData *d, const double *tgt, double wheel_kd) {
    for (int b = 0; b < 10; b++) {
        auto q = d->qpos, v = d->qvel;
        for (int j = 0; j < 4; j++) {
            for (int l = 0; l < 3; l++) {
                int id = 7 + 4 * j + l;
                double vel = v[id - 1], eff = l == 2 ? 320.0 : 200.0, ratio = vel / (l == 2 ? 14.0 : 23.0);
                d->ctrl[j + l * 4] = clip(
                    (l ? 115.0 : 180.0) * (tgt[j + l * 4] - q[id]) - (l ? 3.0 : 4.5) * vel,
                    -eff * clip(1.0 + ratio, 0.0, 1.0),
                    eff * clip(1.0 - ratio, 0.0, 1.0));
            }
            d->ctrl[j + 12] = clip(wheel_kd * (tgt[j + 12] - v[9 + 4 * j]), -20.0, 20.0);
        }
        mj_step(m, d);
    }
    mj_forward(m, d);
}

static void policy_v8pro(
    const double *k, State *st, const double *q, const double *v, const double *R,
    double speed, double rate, double wheel_kd, double tau_div, double ki_mult, double integ_lim,
    double stiction_nm, double *tgt
) {
    auto &S = *st;
    const double h = atan2(R[3], R[0]);
    const double wz = v[3] * R[6] + v[4] * R[7] + v[5] * R[8];
    double vx = v[0] * R[0] + v[1] * R[3] + v[2] * R[6];
    double vy = v[0] * R[1] + v[1] * R[4] + v[2] * R[7];
    double vz = v[0] * R[2] + v[1] * R[5] + v[2] * R[8];
    S.lat += .052 * (vy - S.lat);
    double err = remainder(S.ref - h, 2 * M_PI) - k[39] * S.lat;
    double u = clip(rate + clip(k[20] * err, -.30, .30), -1.18, 1.18);
    double w = clip(u / .75, -1.45, 1.45);

    // Fix M3: Suppress rhythmic 3.56 Hz leg stepping during pure straight rolling (|rate| <= 0.04)
    // unless large heading error (>0.16 rad) requires corrective stepping.
    double raw_gate = clip((abs(rate) + k[40] * abs(err) - k[41]) / k[42], 0.0, 1.0);
    // Suppress micro-stepping on straight driving (|rate| < 0.04), while enabling full V4.4 unloading
    // immediately on high-speed (>= 0.45 m/s) gentle arcs (+/-0.10, +/-0.15) and moderate turns!
    double high_spd_curve = smooth((abs(speed) - 0.42) / 0.14) * smooth((abs(rate) - 0.03) / 0.05);
    double turn_intent = max({high_spd_curve, smooth((abs(rate) - 0.035) / 0.11), smooth((abs(err) - 0.14) / 0.10)});
    double gate = raw_gate * turn_intent;
    S.amp += clip(gate - S.amp, -.06, .06);

    double a = S.amp, accel = (speed - S.prev_v) * 50.0;
    // Bleed speed integrator smoothly to zero when stationary command is given
    if (abs(speed) < 0.015 && abs(rate) < 0.02) {
        S.integ *= 0.85;
    } else {
        S.integ = clip(S.integ + .02 * (speed - vx), -integ_lim, integ_lim);
    }

    // Smooth Coulomb + viscous stiction velocity feedforward: tau_ff / wheel_kd
    double kd_safe = max(1.0, wheel_kd);
    double stic_ff = (stiction_nm / kd_safe) * tanh(speed / 0.045) + (0.50 * (speed / .1129)) / kd_safe;
    double drive_kin = speed / .1129 + stic_ff;
    double drive_fb = (k[35] * (speed - vx) + k[43] * accel) / tau_div + (k[21] * ki_mult) * S.integ;
    double drive = drive_kin + drive_fb;
    double ptr = k[44] * accel, lean = k[45] * speed * rate;

    const double k16_kin = 1.578;

    for (int j = 0; j < 4; j++) {
        int id = 7 + 4 * j;
        double side = j % 2 ? -1.0 : 1.0, end = j < 2 ? 1.0 : -1.0;
        double s = side * end * sin(S.phase), c = side * end * cos(S.phase);
        double hip = side * (k[1] + a * (k[24] + k[6] * s + k[7] * c))
                   + end * w * (k[8] * c + k[9] * s + k[37] * 2 * s * c + k[38] * (c * c - s * s))
                   - k[28] * q[id] + k[29] * (R[7] + lean)
                   + end * clip(k[31] * (wz - u), -.105, .105) + k[36] * vy + k[30] * S.lat;
        double thigh = k[2] + end * k[4] + a * (k[22] + k[10] * s + k[11] * c)
                     - k[27] * (q[id + 1] + .5 * q[id + 2] - .05) + k[46] * side * w + ptr;
        double calf = k[3] + end * k[5]
                    + a * (k[23] + k[12] * s + k[13] * c + k[14] * 2 * s * c + k[15] * (c * c - s * s))
                    - k[26] * side * (R[7] + lean) - k[25] * end * R[6]
                    - k[32] * side * v[3] + k[33] * end * v[4] - k[34] * vz + k[47] * end * accel;
        double s2 = 2 * s * c, c2 = c * c - s * s, fast = clip(abs(rate) / .8, 0.0, 1.0);
        calf += a * ((1 - fast) * (k[50] * s + k[51] * c) + end * (k[52] * s2 + k[53] * c2)
                     + k[54] * (3 * s - 4 * s * s * s) + k[55] * (4 * c * c * c - 3 * c)
                     + side * w * (k[56] * s2 + k[57] * c2));
        hip += a * (side * (1 - fast) * (k[58] * s + k[59] * c) + end * w * (k[60] * s2 + k[61] * c2));

        // Gate wheel harmonics by `a` (S.amp) too so straight-line rolling has zero 3.56 Hz wheel ripple!
        double w_kin = -side * w * k16_kin;
        double turn_stic_ff = (abs(speed) < 0.05) ? (-side * (stiction_nm / kd_safe) * tanh(u / 0.12)) : 0.0;
        double w_surplus = -side * (w * ((k[16] - k16_kin) + a * (k[17] * s + k[18] * c)) + k[19] * (u - wz))
                         + k[48] * (speed - side * .27 * rate - .1129 * v[id + 2]) + a * k[49] * end
                         + a * w * (side * (k[62] * s2 + k[63] * c2) + end * (k[64] * s + k[65] * c));
        double wheel = drive + w_kin + turn_stic_ff + w_surplus / tau_div;

        tgt[j] = clip(hip, -.36, .36);
        tgt[j + 4] = .8799999952316284 + clip(thigh, -1.14, 1.14);
        tgt[j + 8] = -1.659999966621399 + clip(calf, -1.14, 1.14);
        tgt[j + 12] = clip(wheel, -36.0, 36.0);
    }
    S.phase += .02 * 2 * M_PI * k[0];
    S.ref += .02 * rate;
    S.prev_v = speed;
}

extern "C" void stride_v8pro(
    const double *base, const double *x, int pure, State *s, const mjData *d,
    const mjModel *model, mjData *pred, double speed, double rate,
    double wheel_kd, double tau_div, double ki_mult, double integ_lim, double stiction_nm,
    double *tgt
) {
    auto fit = base + 198, susp = fit + 9;
    auto R = d->xmat + 9;
    const double heading = atan2(R[3], R[0]), ref = s->ref, phase = s->phase;
    double b = smooth((abs(rate) - .16) / .17), c = smooth((abs(rate) - .47) / .24);
    auto mix = [&](const double *v, int n) { return (1 - b) * v[0] + b * ((1 - c) * v[n] + c * v[2 * n]); };
    double k[66];
    for (int i = 0; i < 66; i++) k[i] = mix(base + i, 66);
    k[0] = x[0]; k[39] += fit[4]; k[23] += mix(fit + 5, 1); k[24] += fit[8];
    k[12] *= x[4]; k[32] *= x[10]; k[34] *= x[11];
    double lead = rate * (mix(fit, 1) + fit[3] * (abs(speed) - .8) + x[5]);
    double err = remainder(ref - heading, 2 * M_PI);
    double steer = rate + clip(x[8] * err, -.35, .35);

    s->ref = ref + lead;
    for (int i : {8, 9, 31, 37, 38, 60, 61}) k[i] *= x[7];
    for (int i : {16, 17, 18, 19, 62, 63, 64, 65}) k[i] *= x[6];
    policy_v8pro(k, s, d->qpos, d->qvel, R, speed, rate, wheel_kd, tau_div, ki_mult, integ_lim, stiction_nm, tgt);

    s->ref = ref + .02 * rate;
    double diff = clip(x[2] * steer / max(.25, abs(speed)), -.88, .88);
    // Allow gentle sagittal relief stroke during zero-speed skid-turning too (min 0.18 effective speed factor when |rate|>0.15)
    double spd_factor = max(clip(abs(speed) / .8, 0.0, 1.25), 0.22 * smooth((abs(rate) - 0.12) / 0.20));
    double stroke = x[1] * spd_factor * s->amp;
    for (int j = 0; j < 4; j++) {
        double side = j % 2 ? -1.0 : 1.0, diag = side * (j < 2 ? 1.0 : -1.0);
        double dx = .5 * stroke * (1 - side * diff) * diag * sin(phase + x[3]);
        int i = 8 + 4 * j;
        double reach = .35 * (cos(d->qpos[i]) + cos(d->qpos[i] + d->qpos[i + 1]));
        tgt[j + 4] = clip(tgt[j + 4] - dx / max(.30, reach), -.2600000047683716, 2.0199999952316284);
    }
    copy(d->qpos, d->qpos + 23, pred->qpos);
    copy(d->qvel, d->qvel + 22, pred->qvel);
    fill(pred->qacc_warmstart, pred->qacc_warmstart + 22, 0.0);
    advance_500hz(model, pred, tgt, wheel_kd);
    double common = x[9] * susp[0] * (susp[1] * mount_v(d) - mount_v(pred));
    for (int j = 0; j < 4; j++) {
        double u = common - susp[2] * pred->qvel[3] * (j % 2 ? -1.0 : 1.0)
                 + susp[3] * pred->qvel[4] * (j < 2 ? 1.0 : -1.0);
        tgt[8 + j] = clip(tgt[8 + j] + clip((abs(speed) - .12) / .28, 0.0, 1.0) * clip(u, -.032, .032),
                          -2.799999966621399, -.519999966621399);
    }
}
