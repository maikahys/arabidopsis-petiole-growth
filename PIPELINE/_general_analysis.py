#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 18 16:42:18 2026

@author: Benjamin Lapointe

Note: Make sure your mesh doesn't alreayd have stored heat values in it! 
Otherwise, when loading the heatmaps generated here, some cells will have odd values.
Indeed, the pipeline only uses cells that are present from the las titmepoint (look at _prune function),
backtraced to the beginning. So, some cells segmented in the early meshes wouldn't
have heat values for that purpose...

"""

import os

import numpy as np
import pandas as pd
import networkx as nx
import bezier
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d


"""
Pure geometry of the petiole midline. Built from the bezier control points
(the selected cell centroids exported by mgx as a .bez), it rebuilds a plain
conventional Bernstein bezier and samples it uniformly in arclength.

Everything downstream lives in arclength 's' (absolute, [0, length]), the SAME
units as a cell's mgx Bezier_Line_Coord, so cells map straight onto the curve.

Knows nothing about cells, growth or pandas -- just the curve, its tangent and
its curvature, plus interpolation to fetch any of those at arbitrary s.
"""

# handling curve level structures -- regenerating the bezier, parameterizing, curvature compute (& interpolation)
class Midline:

    def __init__(self, control_points, dense_n=5000, sample_spacing=1.0):

        # control points expected as (N, 3); kept as given, the bezier reads them transposed
        self.control_points = np.asarray(control_points, dtype=float)

        self.dense_n = dense_n  # dense eval count, only used to estimate arclength
        self.sample_spacing = sample_spacing  # final spacing between samples, in arclength units

        # filled by the helpers below
        self.bez = None
        self.points = None  # (M, 3) samples, uniform in arclength
        self.arclength = None  # (M,) absolute arclength of each sample, [0, length]
        self.length = None  # scalar total curve length
        self.tangent = None  # (M, 3) unit tangent at each sample
        self.normal = None  # (M, 3) in-plane unit normal, filled by get_frame
        self.plane_normal = None  # (3,) curve plane normal, filled by get_frame
        self.curvature = None  # (M,) unsigned, filled by get_curvature

        self._compute_bez()
        self._parameterize()

    # read control points straight from an mgx .bez file (BezPointList lines, x y z)
    @classmethod
    def from_bez(cls, path, **kwargs):

        points = []
        with open(path, 'r') as f:
            for line in f:
                if not line.startswith("BezPointList:"):
                    continue
                parts = line.replace("BezPointList:", "").split()
                if len(parts) < 3:
                    continue
                points.append([float(v) for v in parts[:3]])

        if len(points) < 2:
            raise ValueError(f"No usable BezPointList found in: {path}")

        return cls(np.array(points), **kwargs)

    # build the conventional bezier; N control points -> single degree-(N-1) curve
    def _compute_bez(self):

        # bezier expects coordinates as: dimension x number_of_points
        nodes = self.control_points.T
        degree = self.control_points.shape[0] - 1

        self.bez = bezier.Curve(nodes, degree=degree)

    # resample the curve uniform in arclength (dense pass estimates length first)
    def _parameterize(self):

        # dense eval over the native [0, 1] parameter, only to measure arclength
        s_dense = np.linspace(0.0, 1.0, self.dense_n)
        curve_dense = self.bez.evaluate_multi(s_dense).T

        seg_len = np.linalg.norm(np.diff(curve_dense, axis=0), axis=1)
        arc_dense = np.r_[0.0, np.cumsum(seg_len)]
        self.length = arc_dense[-1]

        # target arclengths, evenly spaced, with the exact endpoint pinned on
        arc_uniform = np.arange(0.0, self.length, self.sample_spacing)
        self.arclength = np.r_[arc_uniform, self.length]

        # invert arclength -> native parameter, then evaluate the real samples
        s_uniform = interp1d(arc_dense, s_dense)(self.arclength)
        self._s_uniform = s_uniform  # kept for analytic derivative evaluation
        self.points = self.bez.evaluate_multi(s_uniform).T

        # unit tangent; samples are ~uniform in arclength so this is already near unit length
        t = np.gradient(self.points, self.arclength, axis=0)
        self.tangent = t / np.linalg.norm(t, axis=1, keepdims=True)

    # orthonormal frame along the curve: in-plane normal + the (near constant) plane normal
    # plane normal comes from a pca of the samples -- the petiole is ~planar so its weakest axis
    # is stable, unlike the frenet binormal which flips wherever curvature ~ 0
    def get_frame(self):

        # plane normal = smallest-variance pca axis of the sampled points
        centered = self.points - self.points.mean(axis=0)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        self.plane_normal = vh[-1]

        # in-plane normal, perpendicular to the tangent and lying in the curve's plane
        # sign is arbitrary here; the up/down (4/3) labels orient it downstream in Measures
        normal = np.cross(self.plane_normal, self.tangent)
        self.normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)

        return self.normal

    # first and second derivatives of position w.r.t. the bezier native parameter t, evaluated at
    # each arclength sample. a degree-n bezier has a degree-(n-1) first-derivative bezier whose
    # control points are n*(P[i+1] - P[i]), and a degree-(n-2) second-derivative bezier similarly.
    # exact -- no numerical differentiation.
    def _eval_derivatives(self):

        cp = self.control_points  # (N, 3)
        n = cp.shape[0] - 1

        d1_cp = n * (cp[1:] - cp[:-1])  # (N-1, 3)
        d1 = bezier.Curve(d1_cp.T, degree=n - 1).evaluate_multi(self._s_uniform).T  # (M, 3)

        if n < 2:
            d2 = np.zeros_like(d1)
        else:
            d2_cp = (n - 1) * (d1_cp[1:] - d1_cp[:-1])  # (N-2, 3)
            d2 = bezier.Curve(d2_cp.T, degree=n - 2).evaluate_multi(self._s_uniform).T  # (M, 3)

        return d1, d2

    # gaussian smoothing along arclength, works for scalar (M,) or vector (M, k) arrays
    def _smooth(self, arr, window_size):

        arr = np.asarray(arr, dtype=float)

        sigma = window_size / self.sample_spacing
        radius = max(1, int(3 * sigma))

        x = np.arange(-radius, radius + 1)
        kernel = np.exp(-0.5 * (x / sigma) ** 2)
        kernel /= kernel.sum()

        # edge-pad so the curve ends don't get pulled toward zero
        pad = [(radius, radius)] + [(0, 0)] * (arr.ndim - 1)
        arr_pad = np.pad(arr, pad, mode="edge")

        if arr.ndim == 1:
            return np.convolve(arr_pad, kernel, mode="valid")

        out = np.empty_like(arr)
        for j in range(arr.shape[1]):
            out[:, j] = np.convolve(arr_pad[:, j], kernel, mode="valid")
        return out

    # curvature = |dT/ds|, computed from the exact analytic bezier derivatives then smoothed.
    # using r' and r'' avoids differentiating numerically twice (once in _parameterize for the
    # tangent, once again here), which was the source of the edge artifacts.
    # window_size is the gaussian sigma in arclength units; mode='reflect' mirrors the curvature
    # at the boundary instead of clamping to the edge value.
    def get_curvature(self, window_size):

        d1, d2 = self._eval_derivatives()

        # |r' x r''| / |r'|^3  -- exact curvature in arclength, independent of parameterization speed
        cross = np.cross(d1, d2)
        kappa = np.linalg.norm(cross, axis=1) / np.linalg.norm(d1, axis=1) ** 3

        # window_size is the half-width: sigma = window_size/2 so the 1-sigma reach matches
        sigma = 0.5 * window_size / self.sample_spacing
        self.curvature = gaussian_filter1d(kappa, sigma=sigma, mode="reflect")

        return self.curvature

    # fetch any per-sample attribute (by name) interpolated at arclength pos
    # works for scalars and vectors; pos outside the curve comes back as nan
    def interpolation(self, name, pos):

        values = getattr(self, name)
        if values is None:
            raise ValueError(f"Attribute '{name}' is not set yet on Midline.")

        f = interp1d(
            self.arclength,
            values,
            axis=0,
            bounds_error=False,
            fill_value=np.nan,
        )
        return f(pos)


# cell-space side of the pipeline: load the mgx heatmap exports into one tidy table,
# and write computed descriptors back out as mgx-ready label,value heatmaps.
#
# every mgx value heatmap is 'Label,Value' keyed by integer cell label; the up/down parent
# file is 'Label, Parent Label' with 4 = up, 3 = down. files don't always share the exact
# same labels, so we join on label and let the gaps fall to nan.
class Heatmaps:

    def __init__(self, cells=None):
        self.cells = cells  # tidy per-cell frame: label, s, signed_distance, stretch, strain

    # read one mgx heatmap as a label -> value dict (positional, since headers vary)
    @staticmethod
    def _read_map(path):
        df = pd.read_csv(path)
        return dict(zip(df.iloc[:, 0], df.iloc[:, 1]))

    # pull a heatmap's values aligned to a given label order, nan where the label is absent
    @classmethod
    def _match(cls, labels, path):
        m = cls._read_map(path)
        return np.array([m.get(lab, np.nan) for lab in labels], dtype=float)

    # join the four mgx exports into one tidy cell table
    @classmethod
    def from_mgx(cls, coord_csv, dist_csv, side_csv, stretch_csv,
                 side_up=4, side_down=3, use_log_strain=True):

        # stretch drives the cell list; the rest get matched onto it by label
        g = pd.read_csv(stretch_csv)
        labels = g.iloc[:, 0].to_numpy()
        stretch = g.iloc[:, 1].to_numpy(dtype=float)

        s = cls._match(labels, coord_csv)  # position along the bezier
        y = cls._match(labels, dist_csv)  # perpendicular distance, unsigned
        side = cls._match(labels, side_csv)  # up/down parent label, 4 or 3

        # the up/down label signs y: up(4) -> +, down(3) -> -, turning distance into a coordinate
        # this signed transverse axis is what defines the gradient plane downstream
        side_sign = np.full_like(side, np.nan)
        side_sign[side == side_up] = 1.0
        side_sign[side == side_down] = -1.0
        signed_distance = y * side_sign

        # longitudinal strain; log (true/hencky) strain is additive over growth steps, default
        strain = np.log(stretch) if use_log_strain else stretch - 1.0

        cells = pd.DataFrame({
            "label": labels,
            "s": s,
            "signed_distance": signed_distance,
            "stretch": stretch,
            "strain": strain,
        })

        # a cell missing any of its joined values can't enter a fit cleanly -- drop it
        cells = cells.dropna(subset=["s", "signed_distance", "stretch", "strain"])

        return cls(cells.reset_index(drop=True))

    # build the material map between two beziers from the cell lineage. each t1 cell carries a
    # coord on bezier_1; its parent (parents_csv: t1 label -> t0 label, whole-mesh, self-filters)
    # carries a coord on bezier_0. the (s0, s1) pairs ARE the correspondence -- no growth model.
    # returns a callable s0 -> s1 to hand straight to Measures.curvature_change(correspond=...).
    @classmethod
    def lineage_correspondence(cls, coord_0_csv, coord_1_csv, parents_csv):

        coord_0 = cls._read_map(coord_0_csv)  # t0 label -> s on bezier_0
        coord_1 = cls._read_map(coord_1_csv)  # t1 label -> s on bezier_1
        parents = cls._read_map(parents_csv)  # t1 label -> t0 parent label

        s0, s1 = [], []
        for child, s_child in coord_1.items():
            parent = parents.get(child)
            if parent is None:
                continue
            s_parent = coord_0.get(int(parent))
            if s_parent is None:
                continue
            s0.append(s_parent)
            s1.append(s_child)

        s0 = np.array(s0, dtype=float)
        s1 = np.array(s1, dtype=float)

        # several cells can share one t0 parent -> collapse to a single-valued, sorted map
        src_u, inv = np.unique(s0, return_inverse=True)
        tgt_mean = np.zeros_like(src_u)
        counts = np.zeros_like(src_u)
        np.add.at(tgt_mean, inv, s1)
        np.add.at(counts, inv, 1.0)
        tgt_mean /= counts

        # callable source -> target, linearly extrapolated past the tracked span
        return interp1d(src_u, tgt_mean, bounds_error=False, fill_value="extrapolate")

    # inverse material correspondence: callable mapping s_1 -> s_0. each t1 child has exactly one
    # t0 parent so the map is 1:1 from the t1 side (no collapsing needed; duplicates averaged for safety).
    @classmethod
    def lineage_back(cls, coord_0_csv, coord_1_csv, parents_csv):

        coord_0 = cls._read_map(coord_0_csv)
        coord_1 = cls._read_map(coord_1_csv)
        parents = cls._read_map(parents_csv)

        s0, s1 = [], []
        for child, s_child in coord_1.items():
            parent = parents.get(child)
            if parent is None:
                continue
            s_parent = coord_0.get(int(parent))
            if s_parent is None:
                continue
            s0.append(float(s_parent))
            s1.append(float(s_child))

        s0 = np.array(s0)
        s1 = np.array(s1)

        # polynomial fit instead of piecewise linear: cell bezier coordinates carry a few-micron
        # MGX measurement noise that makes the raw (s1, s0) pairs locally non-monotone, which
        # shows as x-axis saccades when the dense result["s"] grid is mapped through the interpolator.
        # a cubic polynomial fits the genuine smooth material deformation while averaging the noise away.
        deg = min(3, len(s1) - 1)
        coeffs = np.polyfit(s1, s0, deg=deg)
        return np.poly1d(coeffs)

    # restrict the cell table in place to a reference timepoint: keep cells that survive to it
    # ('present') and whose material position correspond(s) lands within its bezier span [0, length].
    # dropped cells simply carry no value in any downstream heatmap.
    def crop(self, present, correspond, length):

        labels = self.cells["label"].to_numpy()
        s_ref = correspond(self.cells["s"].to_numpy())  # material position on the reference bezier

        keep = (
            np.array([int(lab) in present for lab in labels])
            & (s_ref >= 0.0)
            & (s_ref <= length)
        )

        self.cells = self.cells.loc[keep].reset_index(drop=True)
        return self

    # write per-sample descriptors back as mgx label,value heatmaps, one csv per column.
    # each descriptor lives on the midline samples (in arclength); we fetch its value at every
    # cell's own s, so mgx can recolour the real mesh from it.
    #
    # scale_by_side: columns scaled by the cell's signed distance y. for a gradient-like quantity
    # value*y is the true per-cell excess relative to the midline (excess strain = gradient * y),
    # which also flips sign across the bezier -- the interpretable heatmap to look at.
    # max_dist: keep only cells within this |signed_distance| of the bezier. use for midline-only
    # quantities (e.g. the curvature-change concordance, which only makes sense on the midline).
    def write(self, midline, result, columns, out_dir, prefix="", scale_by_side=(), max_dist=None):

        os.makedirs(out_dir, exist_ok=True)
        s_cells = self.cells["s"].to_numpy()
        y = self.cells["signed_distance"].to_numpy()
        midline_cell = np.abs(y) <= max_dist if max_dist is not None else np.full(y.shape, True)
        written = {}

        for col in columns:
            # interpolate the descriptor (defined on midline.arclength) onto each cell's s
            f = interp1d(midline.arclength, result[col].to_numpy(),
                         bounds_error=False, fill_value=np.nan)
            values = f(s_cells)

            # scale by the cell's signed distance -> per-cell excess (gradient * y)
            if col in scale_by_side:
                values = values * y

            # cells without a value (cropped region / empty window) or off the midline (when max_dist
            # is set) are left OUT of the csv entirely, not written as nan, so mgx shows nothing there
            heat = pd.DataFrame({"Label": self.cells["label"], "Value": values})
            heat = heat[midline_cell].dropna(subset=["Value"])

            path = os.path.join(out_dir, f"{prefix}{col}.csv")
            heat.to_csv(path, index=False)
            written[col] = path

        return written


# the measures repertory: pure windowed computations over a Midline (+ its cell table).
# nothing is stored here -- each method returns plain arrays aligned to midline.arclength,
# ready to drop into a result table or push back out as heatmaps.
class Measures:

    # local differential-growth model in a sliding arclength window:
    #   strain ~ gradient * signed_distance + baseline
    # strain is the longitudinal log-strain (log stretch); baseline is its value on the midline and
    # gradient is its transverse slope -- the transverse gradient of log-stretch that drives bending.
    @staticmethod
    def growth_gradient(midline, cells, window_size, min_cells=3):

        centers = midline.arclength

        s   = cells["s"].to_numpy()
        y   = cells["signed_distance"].to_numpy()
        e   = cells["strain"].to_numpy()   # log(stretch)
        lam = cells["stretch"].to_numpy()  # stretch (lambda)

        baseline          = np.full(centers.shape, np.nan)
        gradient          = np.full(centers.shape, np.nan)
        gradient_std      = np.full(centers.shape, np.nan)
        baseline_stretch  = np.full(centers.shape, np.nan)
        gradient_stretch  = np.full(centers.shape, np.nan)

        half = 0.5 * window_size

        for i, c in enumerate(centers):

            w = (s >= c - half) & (s < c + half)
            if np.count_nonzero(w) < min_cells:
                continue

            try:
                # log-strain space: strain ~ a*y + b
                (a, b), cov = np.polyfit(y[w], e[w], 1, cov=True)
                gradient[i]     = a
                baseline[i]     = b
                gradient_std[i] = np.sqrt(cov[0, 0])

                # stretch space: lambda ~ a*y + b  (direct, no log)
                (a_s, b_s), _ = np.polyfit(y[w], lam[w], 1, cov=True)
                gradient_stretch[i] = a_s
                baseline_stretch[i] = b_s

            except Exception:
                continue

        sigma = 0.5 * window_size / midline.sample_spacing

        def _smooth(arr):
            out = arr.copy()
            finite = np.isfinite(out)
            if finite.sum() < 2:
                return out
            out[~finite] = np.interp(np.where(~finite)[0],
                                     np.where(finite)[0], out[finite])
            out = gaussian_filter1d(out, sigma=sigma, mode="reflect")
            out[~finite] = np.nan
            return out

        return {
            "baseline":         _smooth(baseline),
            "gradient":         _smooth(gradient),
            "gradient_std":     _smooth(gradient_std),
            "baseline_stretch": _smooth(baseline_stretch),
            "gradient_stretch": _smooth(gradient_stretch),
        }

    # decompose a curve's curvature vector dT/ds into the part lying IN the leaf (gradient)
    # plane and the part pointing OUT of it. the gradient plane is span(tangent, in-plane
    # normal), so its normal is simply midline.plane_normal. BOTH parts are signed: out-of-plane
    # along plane_normal, in-plane along the in-plane normal -- so a bend can invert direction (the
    # sign is in the geometric frame; orienting it absolutely to up/down needs cell centroids).
    @staticmethod
    def curvature_components(midline, window_size):

        if midline.normal is None:
            midline.get_frame()

        d1, d2 = midline._eval_derivatives()

        # analytic curvature vector dT/ds = (r'' |r'|^2 - r' (r'·r'')) / |r'|^4
        # same derivation as get_curvature but keeps the full vector for in/out decomposition
        d1_norm2 = np.sum(d1 ** 2, axis=1, keepdims=True)
        d1_dot_d2 = np.sum(d1 * d2, axis=1, keepdims=True)
        kvec = (d2 * d1_norm2 - d1 * d1_dot_d2) / (d1_norm2 ** 2)  # (M, 3)

        n = midline.plane_normal  # (3,) constant leaf-plane normal

        kappa_out = kvec @ n
        k_in_vec = kvec - np.outer(kappa_out, n)
        kappa_in = np.einsum("ij,ij->i", k_in_vec, midline.normal)

        # window_size is the half-width: sigma = window_size/2, matching growth_gradient's convention
        sigma = 0.5 * window_size / midline.sample_spacing
        kappa_in = gaussian_filter1d(kappa_in, sigma=sigma, mode="reflect")
        kappa_out = gaussian_filter1d(kappa_out, sigma=sigma, mode="reflect")

        return {"kappa_in": kappa_in, "kappa_out": kappa_out}

    # change in in-plane / out-of-plane curvature from curve_0 to curve_1.
    # the curve grew, so a material point at s0 on curve_0 sits at a stretched arclength on
    # curve_1; 'correspond' maps s0 -> s1 so we difference the SAME material point. default
    # maps by arclength fraction (uniform-growth approx) -- pass a callable built from the
    # midline stretch for the rigorous growth-integrated map.
    @staticmethod
    def curvature_change(midline_0, midline_1, window_size, correspond=None):

        c0 = Measures.curvature_components(midline_0, window_size)
        c1 = Measures.curvature_components(midline_1, window_size)

        s0 = midline_0.arclength

        if correspond is None:
            # uniform-growth fallback: same fractional position along the curve
            s1 = (s0 / midline_0.length) * midline_1.length
        else:
            s1 = correspond(s0)

        # pull curve_1's components at the corresponding positions onto curve_0's grid
        kin_1 = interp1d(midline_1.arclength, c1["kappa_in"],
                         bounds_error=False, fill_value=np.nan)(s1)
        kout_1 = interp1d(midline_1.arclength, c1["kappa_out"],
                          bounds_error=False, fill_value=np.nan)(s1)

        # the two plane normals come from independent pca -- align their sign so both the in-plane
        # and out-of-plane curvatures are measured against the same side of the leaf (flipping the
        # plane normal flips the in-plane normal too, hence both components)
        if np.dot(midline_0.plane_normal, midline_1.plane_normal) < 0:
            kin_1 = -kin_1
            kout_1 = -kout_1

        return {
            "dkappa_in": kin_1 - c0["kappa_in"],
            "dkappa_out": kout_1 - c0["kappa_out"],
        }


# chaining timepoints together: run the single-interval pipeline over each consecutive pair,
# so multiple timepoints can be processed one after another (and later compared for periodicity).
# lists are indexed by timepoint; stretch[i] and parents[i] cover the interval i -> i+1.
class Period:

    def __init__(self, bez, coord, dist, side, stretch, parents,
                 growth_window=30, curvature_window=30):

        self.bez = bez  # per timepoint
        self.coord = coord  # per timepoint
        self.dist = dist  # per timepoint
        self.side = side  # per timepoint
        self.stretch = stretch  # per interval (growth i -> i+1)
        self.parents = parents  # per interval (lineage t_{i+1} -> t_i)

        self.growth_window = growth_window
        self.curvature_window = curvature_window

        self.intervals = []  # one result bundle per interval, filled by run()

    # full pipeline for one interval (timepoint i -> i+1): both midlines, the cropped cell table,
    # the growth gradient and the curvature change, assembled into a per-sample result table
    @staticmethod
    def run_interval(bez_0, bez_1, coord_0, coord_1, dist_0, side_0, stretch, parents_1,
                     growth_window, curvature_window,
                     crop_present=None, crop_correspond=None, crop_length=None):

        midline_0 = Midline.from_bez(bez_0)
        midline_1 = Midline.from_bez(bez_1)

        heat = Heatmaps.from_mgx(coord_0, dist_0, side_0, stretch)
        correspond = Heatmaps.lineage_correspondence(coord_0, coord_1, parents_1)

        # crop to the reference timepoint -- by default the immediate next one (cells present at t1),
        # but Period passes the LAST timepoint (its surviving cells from Period._prune + a frame->last
        # map + last length) so the whole chain shares one frame, limited by the final bezier
        present = crop_present if crop_present is not None else \
            {int(p) for p in Heatmaps._read_map(parents_1).values()}
        crop_c = crop_correspond if crop_correspond is not None else correspond
        crop_l = crop_length if crop_length is not None else midline_1.length
        heat.crop(present, crop_c, crop_l)

        grad = Measures.growth_gradient(midline_0, heat.cells, growth_window)
        dkap = Measures.curvature_change(midline_0, midline_1, curvature_window, correspond=correspond)

        result = pd.DataFrame({"s": midline_0.arclength})
        result["curvature"] = midline_0.get_curvature(curvature_window)
        for measured in (grad, dkap):
            for name, col in measured.items():
                result[name] = col

        return {"result": result, "heat": heat, "midline_0": midline_0, "midline_1": midline_1}

    # build the lineage graph across all timepoints from the sequential parent files, then keep only
    # the cells whose lineage runs unbroken from the FIRST timepoint to the LAST. nodes are
    # (timepoint, label) -- labels repeat across timepoints so they must be qualified; edges run
    # parent -> child. returns the surviving label set per timepoint; everything else is pruned from
    # both the heatmaps and the fits.
    def _prune(self):

        g = nx.DiGraph()

        # edge parent(t_i) -> child(t_{i+1}); parents[i] maps child label -> parent label
        for i, parents_csv in enumerate(self.parents):
            p = Heatmaps._read_map(parents_csv)
            for child, parent in p.items():
                g.add_edge((i, int(parent)), (i + 1, int(child)))

        last = len(self.parents)  # index of the last timepoint
        first_nodes = [n for n in g.nodes if n[0] == 0]
        last_nodes = [n for n in g.nodes if n[0] == last]

        # virtual source/sink -> forward and backward reachability in one traversal each
        g.add_edges_from(("SRC", n) for n in first_nodes)
        g.add_edges_from((n, "SNK") for n in last_nodes)

        # present from beginning to end = reachable from the first AND able to reach the last
        span = nx.descendants(g, "SRC") & nx.ancestors(g, "SNK")

        per_t = [set() for _ in range(last + 1)]
        for t, label in span:
            per_t[t].add(label)

        return per_t

    # per-interval callables mapping each interval's own s back to bezier_0's arclength frame.
    # interval 0 is identity; interval i chains the inverse correspondences i-1 -> 0.
    # used to plot descriptors (e.g. dkappa_in) from all intervals on a common material x-axis.
    def ref_frame(self):

        inv = [Heatmaps.lineage_back(self.coord[i], self.coord[i + 1], self.parents[i])
               for i in range(len(self.parents))]

        maps = []
        for i in range(len(self.parents)):
            chain = list(reversed(inv[:i]))  # empty for i=0; [inv[0]] for i=1; [inv[1],inv[0]] for i=2

            def to_ref(s, chain=chain):
                for f in chain:
                    s = f(s)
                return s

            maps.append(to_ref)

        return maps

    # for each interval, a callable mapping its own frame through to the last timepoint, plus the
    # last bezier's length -- the geometric crop to the final reference extent
    @staticmethod
    def crop_to_last(coord, parents, bez_last):

        length_last = Midline.from_bez(bez_last).length
        corr = [Heatmaps.lineage_correspondence(coord[i], coord[i + 1], parents[i])
                for i in range(len(parents))]

        targets = []
        for i in range(len(parents)):
            chain = corr[i:]  # compose this frame's map through to the last timepoint

            def to_last(s, chain=chain):
                for c in chain:
                    s = c(s)
                return s

            targets.append((to_last, length_last))

        return targets

    # run every consecutive interval and collect their result bundles
    def run(self):

        per_t = self._prune()  # cells with an unbroken lineage from first to last timepoint
        targets = self.crop_to_last(self.coord, self.parents, self.bez[-1])

        self.intervals = []
        for i in range(len(self.stretch)):
            to_last, length_last = targets[i]
            self.intervals.append(self.run_interval(
                self.bez[i], self.bez[i + 1],
                self.coord[i], self.coord[i + 1],
                self.dist[i], self.side[i], self.stretch[i], self.parents[i],
                self.growth_window, self.curvature_window,
                crop_present=per_t[i], crop_correspond=to_last, crop_length=length_last,
            ))
        return self.intervals

    # write every interval's descriptors as heatmaps, one labelled file per timepoint (tag prefix),
    # so the timepoints can be compared side by side. call after run(); tags has one entry per interval.
    def write(self, grad_out, curv_out, tags):

        grad_cols = ["gradient"]
        curv_cols = ["dkappa_in", "dkappa_out"]

        written = {}
        for bundle, tag in zip(self.intervals, tags):
            heat = bundle["heat"]
            m0 = bundle["midline_0"]
            result = bundle["result"]

            w = heat.write(m0, result, grad_cols, grad_out, prefix=tag + "_", scale_by_side=grad_cols)
            w.update(heat.write(m0, result, curv_cols, curv_out, prefix=tag + "_"))
            written[tag] = w

        return written

    # track every cell persisting from first to last timepoint, reading the chosen per-s descriptors
    # at the cell's OWN position at each timepoint. each final cell is traced back through the parent
    # files (one parent per cell -> unambiguous). returns {column: array (n_cells, n_intervals)} for
    # plotting per-cell trajectories through time. call after run() (and after the descriptor columns
    # have been added to each interval's result).
    def cell_tracks(self, columns):

        coords = [Heatmaps._read_map(c) for c in self.coord]   # label -> s, per timepoint
        pmaps = [Heatmaps._read_map(p) for p in self.parents]  # child -> parent, per interval
        n = len(self.parents)

        # per-interval interpolator of each column over its own midline arclength
        interps = []
        for bundle in self.intervals:
            m, result = bundle["midline_0"], bundle["result"]
            interps.append({col: interp1d(m.arclength, result[col].to_numpy(),
                                          bounds_error=False, fill_value=np.nan)
                            for col in columns})

        series = {col: [] for col in columns}
        for cell in pmaps[-1]:  # cells at the last timepoint
            labels = [None] * (n + 1)
            labels[n] = cell
            for k in range(n, 0, -1):  # trace the lineage back to t0
                labels[k - 1] = pmaps[k - 1].get(labels[k])

            if any(lab is None for lab in labels):
                continue

            # read each descriptor at the cell's position at each timepoint it exists as an interval start
            for col in columns:
                series[col].append([float(interps[i][col](coords[i].get(labels[i], np.nan)))
                                    for i in range(n)])

        return {col: np.array(v, dtype=float) for col, v in series.items()}