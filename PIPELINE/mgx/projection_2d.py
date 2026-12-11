#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May  6 14:27:50 2026

@author: Benjamin Lapointe

Script to extract 2d coordinates from cell projections.
Run after orienting the mesh in the direction you want (and use the reference view_file for good run in FIJI).
Outputs the coordinates of mesh vertices in a 2D orthographic view, according to current orientation.
"""

import csv

# ------------------------------------------------------------
# Helper func
# ------------------------------------------------------------

def transform_point(x,y,z,m):
    return (
        m[0][0]*x + m[0][1]*y + m[0][2]*z,
        m[1][0]*x + m[1][1]*y + m[1][2]*z,
        m[2][0]*x + m[2][1]*y + m[2][2]*z
    )

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

# Paths

base_path = '/home/user/Desktop/MAIKA/'
data_path = base_path + 'DATA/'
in_path = data_path + 'IN/'
out_path = data_path + 'OUT/'
pipeline = base_path + 'PIPELINE/mgx/'

view_file = pipeline + 'proj_2d_view.mgxv'
temp_view_file = pipeline + 'temp_view.mgxv'

export_mesh = out_path + 'temp.ply'
bez_file = in_path + '2D_0105_aligned.bez'  # <-- replace with name

bez_2d = out_path + 'bez_2d.csv'  # <-- replace with name
mesh_2d = out_path + 'mesh_2d.csv'  # <-- replace with name
snap_file = out_path + 'cells_heat.png'  # <-- replace with name

# Filter out unnecessary mesh components
Process.Mesh__Selection__Unselect()
Process.Mesh__Selection__Select_Unlabeled('No')
Process.Mesh__Structure__Delete_Selection()
Process.Mesh__Selection__Unselect()

# Save current camera state to temp file
Process.Misc__System__Save_View(temp_view_file)

# Read CameraFrame from temp view
with open(temp_view_file, "r") as f:
    for i, line in enumerate(f, start=1):
        if i == 75:
            frame = line
            vals = [float(x) for x in line.replace("CameraFrame:", "").strip().split()]
            arr = [vals[j::4] for j in range(4)]

print('arr', arr)

# Write current camera frame into reference view and take snapshot
with open(view_file, "r+") as f:
    lines = f.readlines()

    lines[74] = frame.strip() + "\n"

    f.seek(0)
    f.writelines(lines)
    f.truncate()

Process.Misc__System__Load_View(view_file)
Process.Misc__System__Snapshot(snap_file, 'false', '0', '0', '1.0', '95')

# Export mesh
Process.Mesh__System__Export(export_mesh, 'PLY Ascii', 'No', '0', 'Yes', 'No')

# convert PLY mesh -> 2D CSV
with open(export_mesh,"r") as fin, open(mesh_2d,"w") as fout:

    w = csv.writer(fout)
    w.writerow(["x2d","y2d","label"])

    n_vertices = None
    header_done = False
    vcount = 0

    for line in fin:

        parts = line.strip().split()

        # parse header
        if not header_done:
            if len(parts) >= 3 and parts[0] == "element" and parts[1] == "vertex":
                n_vertices = int(parts[2])
            if parts and parts[0] == "end_header":
                header_done = True
            continue

        # vertex block only
        if n_vertices is not None and vcount >= n_vertices:
            break

        if len(parts) < 4:
            continue

        try:
            x,y,z = float(parts[0]), float(parts[1]), float(parts[2])
            label = parts[3]
        except:
            continue

        xt,yt,zt = transform_point(x,y,z,arr)

        w.writerow([xt,yt,label])
        vcount += 1
        
# Convert BEZ -> 2D CSV
with open(bez_file, "r") as fin, open(bez_2d, "w") as fout:

    writer = csv.writer(fout)
    writer.writerow(["x2d", "y2d"])

    for line in fin:

        line = line.strip()

        # only parse control point lines
        if not line.startswith("BezPointList:"):
            continue

        parts = line.replace("BezPointList:", "").strip().split()

        if len(parts) < 3:
            continue

        try:
            x = float(parts[0])
            y = float(parts[1])
            z = float(parts[2])

        except:
            continue

        xt, yt, zt = transform_point(x, y, z, arr)

        # orthographic projection
        writer.writerow([xt, yt])