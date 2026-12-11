"""Finite circular-arc prediction adapted from Polko et al., New Phytol. 193:339–348.

This is NOT a reproduction of the calibrated published Figure 6. Tracked stretch
ratios replace the paper's cell-length/cell-number reconstruction. No 8% cell-number
correction or fit to measured final curvature is used. The user's 600-unit window
replaces the paper's 200-um sections. A constant thickness during each interval,
symmetric offsets about the midline, and planar bending are assumed.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d

COL_PLUS = 'dkappa_in_pred_fig6_positive_up'
COL_MINUS = 'dkappa_in_pred_fig6_positive_down'
COLORS = ['#0072B2', '#D55E00', '#009E73']


def circular_arc_change(kappa0, stretch_up, stretch_down, thickness, positive_side=1):
    """Return delta curvature in the existing PCA frame, not final curvature.

    positive_side=+1: positive PCA curvature bends toward positive signed_distance.
    positive_side=-1: positive PCA curvature bends toward negative signed_distance.
    The baseline frame is transformed BEFORE predicting; branches are generally
    not simple sign flips because both retain the initial curvature.

    For unit initial midline length and d=thickness, in the up-positive frame:
      i0 = 1 - k0*d/2; j0 = 1 + k0*d/2
      i1 = stretch_up*i0; j1 = stretch_down*j0
      k1 = 2*(j1-i1)/(d*(i1+j1)); delta = k1-k0.
    This follows from i=(r-d/2)*theta and j=(r+d/2)*theta,
    including the straight-arc limit without dividing by k0.
    Nonpositive stretches/thickness or |k0*d/2|>=1 yield NaN.
    """
    if positive_side not in (-1, 1):
        raise ValueError('positive_side must be +1 or -1')
    k0, up, down, d = np.broadcast_arrays(
        np.asarray(kappa0, float), np.asarray(stretch_up, float),
        np.asarray(stretch_down, float), np.asarray(thickness, float))
    k = positive_side * k0
    i0, j0 = 1 - k*d/2, 1 + k*d/2
    i1, j1 = up*i0, down*j0
    valid = (np.isfinite(k0) & np.isfinite(up) & np.isfinite(down) & np.isfinite(d)
             & (up > 0) & (down > 0) & (d > 0) & (i0 > 0) & (j0 > 0))
    with np.errstate(divide='ignore', invalid='ignore'):
        answer = positive_side * (2*(j1-i1)/(d*(i1+j1)) - k)
    return np.where(valid, answer, np.nan)


def _smooth_supported(values, sigma):
    """Use the pipeline's interpolate/smooth/restore-mask convention."""
    values = np.asarray(values, float)
    finite = np.isfinite(values)
    if finite.sum() < 2 or sigma <= 0:
        return values.copy()
    idx = np.arange(len(values))
    filled = np.interp(idx, idx[finite], values[finite])
    out = gaussian_filter1d(filled, sigma=sigma, mode='reflect')
    out[~finite] = np.nan
    return out


def add_prediction(bundle, window_size, curvature_window, min_cells_per_side=3,
                   positive_side=None, fixed_thickness=None):
    """Add predictions and auditable input columns in place.

    Side groups use existing signed_distance (>0/<0), i.e. default labels 4/3.
    Anatomical naming is deliberately avoided. Effective thickness is the sum of
    per-side mean absolute cell-to-Bezier distances, NOT a surface measurement.
    fixed_thickness optionally supplies an independently measured thickness.
    positive_side=None retains BOTH unverified orientation hypotheses.
    """
    import _general_analysis as ga
    if window_size <= 0 or curvature_window <= 0 or min_cells_per_side < 1:
        raise ValueError('Window sizes and minimum cell count must be positive')
    if positive_side not in (None, -1, 1):
        raise ValueError('positive_side must be None, +1 or -1')
    if fixed_thickness is not None and (not np.isfinite(fixed_thickness) or fixed_thickness <= 0):
        raise ValueError('fixed_thickness must be finite and positive')
    result, midline, cells = bundle['result'], bundle['midline_0'], bundle['heat'].cells
    centers = result['s'].to_numpy()
    if not np.array_equal(centers, midline.arclength):
        raise ValueError('Result grid must match midline_0.arclength')
    s = cells['s'].to_numpy(float)
    y = cells['signed_distance'].to_numpy(float)
    lam = cells['stretch'].to_numpy(float)
    good = np.isfinite(s) & np.isfinite(y) & np.isfinite(lam) & (lam > 0)
    n = len(centers)
    up, down, d = (np.full(n, np.nan) for _ in range(3))
    n_up, n_down = np.zeros(n, int), np.zeros(n, int)
    for idx, center in enumerate(centers):
        w = good & (s >= center-window_size/2) & (s < center+window_size/2)
        u, v = w & (y > 0), w & (y < 0)
        n_up[idx], n_down[idx] = u.sum(), v.sum()
        if min(n_up[idx], n_down[idx]) < min_cells_per_side:
            continue
        up[idx], down[idx] = lam[u].mean(), lam[v].mean()
        d[idx] = fixed_thickness if fixed_thickness is not None else y[u].mean()-y[v].mean()
    sigma = .5 * window_size / midline.sample_spacing
    result['fig6_stretch_up_raw'] = up
    result['fig6_stretch_down_raw'] = down
    result['fig6_thickness_raw'] = d
    up, down, d = (_smooth_supported(a, sigma) for a in (up, down, d))
    k0 = ga.Measures.curvature_components(midline, curvature_window)['kappa_in']
    result['fig6_kappa_in_0'] = k0
    result['fig6_stretch_up'] = up
    result['fig6_stretch_down'] = down
    result['fig6_thickness'] = d
    result['fig6_n_up'] = n_up
    result['fig6_n_down'] = n_down
    result[COL_PLUS] = circular_arc_change(k0, up, down, d, 1)
    result[COL_MINUS] = circular_arc_change(k0, up, down, d, -1)
    bundle['figure6_settings'] = {
        'model': 'Figure 6-inspired circular arc, adapted to tracked stretch',
        'window_size': float(window_size), 'curvature_window': float(curvature_window),
        'min_cells_per_side': int(min_cells_per_side), 'positive_side': positive_side,
        'thickness': 'sum of per-side mean distances' if fixed_thickness is None else float(fixed_thickness),
        'thickness_constant_over_interval': True, 'symmetric_offsets': True,
        'cell_number_correction': False, 'fitted_to_measured_final_curvature': False,
        'input_smoothing_sigma': float(.5*window_size),
        'extra_output_smoothing': False,
    }
    return result


def _specs(positive_side):
    specs = [('dkappa_in_pred', 'Existing: -gradient × baseline', '--')]
    if positive_side in (None, 1):
        specs.append((COL_PLUS, 'Arc model: positive bend toward label 4 (+y)', '-.'))
    if positive_side in (None, -1):
        specs.append((COL_MINUS, 'Arc model: positive bend toward label 3 (-y)', ':'))
    return specs


def plot_cell_comparison(bundles, tags, output_dir, positive_side=None):
    """Original predictor plus arc alternatives, with a common finite-cell mask.

    Preserve original evaluation of the legacy predictor: interpolate gradient
    and baseline separately, then multiply. Arc predictions are interpolated.
    r and NRMSE describe agreement; overlapping-window samples are not independent.
    """
    specs = _specs(positive_side)
    fig, axes = plt.subplots(1, len(specs), figsize=(6*len(specs), 5.3),
                             squeeze=False, sharex=True, sharey=True)
    axes = axes[0]
    reports, extents = [], []
    for i, (tag, bundle) in enumerate(zip(tags, bundles)):
        result = bundle['result']
        cell_s = bundle['heat'].cells['s'].to_numpy()
        def at(col):
            return interp1d(result['s'], result[col], bounds_error=False,
                            fill_value=np.nan)(cell_s)
        measured = at('dkappa_in')
        predictions = [-at('gradient')*at('baseline') if col == 'dkappa_in_pred' else at(col)
                       for col, _, _ in specs]
        ok = np.isfinite(measured)
        for pred in predictions:
            ok &= np.isfinite(pred)
        m = measured[ok]
        for ax, prediction, (col, _, _) in zip(axes, predictions, specs):
            pred = prediction[ok]
            report = {'interval': tag, 'prediction': col, 'n_cells_common': int(ok.sum())}
            if len(m):
                extents.extend([m.min(), m.max(), pred.min(), pred.max()])
                rmse = float(np.sqrt(np.mean((pred-m)**2)))
                nrmse = rmse/np.std(m) if np.std(m) > 0 else np.nan
                r = float(np.corrcoef(pred, m)[0, 1]) if len(m)>1 and np.std(pred)>0 and np.std(m)>0 else np.nan
                report.update(r=r if np.isfinite(r) else None, rmse=rmse,
                              nrmse=float(nrmse) if np.isfinite(nrmse) else None)
                ax.scatter(pred, m, s=12, alpha=.5, color=COLORS[i % len(COLORS)],
                           label=f'{tag}\nr={r:+.2f}, NRMSE={nrmse:.2f}, n={len(m)}')
            reports.append(report)
    lo, hi = (min(extents), max(extents)) if extents else (-1, 1)
    pad = max((hi-lo)*.05, 1e-8)
    for ax, (_, title, _) in zip(axes, specs):
        ax.plot([lo-pad,hi+pad], [lo-pad,hi+pad], color='.5', ls='--', lw=1)
        ax.set(xlim=(lo-pad,hi+pad), ylim=(lo-pad,hi+pad),
               xlabel='Predicted curvature change (1 / length unit)', title=title)
        ax.set_aspect('equal', adjustable='box')
        ax.grid(alpha=.15)
        if ax.collections:
            ax.legend(fontsize=8)
    axes[0].set_ylabel('Measured dkappa_in (1 / length unit)')
    fig.suptitle('Measured vs predicted | circular-arc adaptation; orientation hypotheses unverified'
                 if positive_side is None else 'Measured vs predicted | circular-arc adaptation')
    fig.tight_layout()
    _save(fig, output_dir, 'measured_vs_predicted_figure6')
    Path(output_dir, 'figure6_comparison_metrics.json').write_text(json.dumps(reports, indent=2, allow_nan=False))
    return fig


def plot_profiles(bundles, tags, ref_maps, output_dir, positive_side=None):
    """One panel per interval; shared material coordinate and common vertical scale."""
    fig, axes = plt.subplots(len(bundles), 1, figsize=(10, 3.2*len(bundles)),
                             sharex=True, sharey=True, squeeze=False)
    for ax, tag, bundle, to_ref in zip(axes[:, 0], tags, bundles, ref_maps):
        result = bundle['result']
        s = to_ref(result['s'].to_numpy())
        ax.plot(s, result['dkappa_in'], color='#222222', lw=2, label='Measured dkappa_in')
        for color, (col, label, style) in zip(COLORS, _specs(positive_side)):
            ax.plot(s, result[col], color=color, ls=style, lw=2, label=label)
        ax.axhline(0, color='.7', lw=.7)
        ax.set(title=tag, ylabel='Curvature change\n(1 / length unit)')
        ax.grid(alpha=.15)
    axes[0, 0].legend(fontsize=8, loc='best')
    axes[-1, 0].set_xlabel('s0: arclength on first Bezier (input length unit)')
    fig.suptitle('Measured and predicted curvature change | Figure 6-inspired arc model')
    fig.text(.02,.008,'Thickness estimated from cell distances; fixed during each interval. '
             + ('Both sign hypotheses shown.' if positive_side is None else 'Sign specified in RUN.py.'), fontsize=9)
    fig.tight_layout(rect=(0,.025,1,.96))
    _save(fig, output_dir, 'dkappa_in_figure6_comparison')
    return fig


def write_metadata(bundles, tags, output_dir):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    report = []
    for tag, bundle in zip(tags, bundles):
        result = bundle['result']
        d = result['fig6_thickness'].to_numpy()
        finite = d[np.isfinite(d)]
        report.append(dict(interval=tag, **bundle['figure6_settings'],
                           thickness_range=[float(finite.min()), float(finite.max())] if len(finite) else None,
                           finite_positive_up=int(np.isfinite(result[COL_PLUS]).sum()),
                           finite_positive_down=int(np.isfinite(result[COL_MINUS]).sum())))
    Path(output_dir, 'figure6_model_settings.json').write_text(json.dumps(report, indent=2, allow_nan=False))


def _save(fig, output_dir, stem):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(Path(output_dir, f'{stem}.{ext}'), dpi=200, bbox_inches='tight')
