#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 12 11:46:12 2026

@author: Benjamin Lapointe

To generate the bezier like I have: 
- Reset the parents.
- Select the file of cells you wish to use.
- Set their parent to 1.
- Select one of the end cells of the bezier (I have used the one close to the leaf),
and set its parent label to 3.
- Save the parents to the bezier parent file.

Note: Make sure to check correspondence between the different meshes!!!
(Process.Mesh__Cell_Axis__PDG__Check_Correspondence), and look at the visual.
In some instances, you will see cells in red - it means some cells junctions are
not matching between 2 timepoints. Thus, you might need to redo a bit of manual
segmentation near the problematic junctions, because otherwise you might get 
cells missing their long growth values...

"""

# ---- Config
# NOTE: You can adjust the naming patterns to have an easier time setting up the config...
# For instance, instead of using date as prefixes, use something more predictable like just the xD_xxxx 
# if it follows a certain pattern... although if it does not bother you you can just adjust this config ;)

root = '/media/user/DATA/PROJECTS/MAIKA/DATA/'

view_file = '/media/user/DATA/PROJECTS/MAIKA/PIPELINE/mgx/temp_view.mgxv'

# meshes to use in mgx (just need to change 'sel' to point at the correct items in msh_list)
mesh_path = root + 'mesh/'
msh_list = ['260430_1D_0955_aligned-to-LT_23mh.mgxm',
            '260430_1D_1755_aligned-to-LT_24mh.mgxm',
            '260430_2D_0105_mesh_aligned-to-LT18.mgxm',
            '260325_2D_0935_mesh_11mh.mgxm',
            ]

# parents
parent_path = root + 'parents/'
parent_list = ['260430_1D_1755_parents.csv',
               '260430_2D_0105_parents.csv',
               '260325_2D_0935_parents.csv'
               ]

# parents (bezier line)
bez_path_parents = root + 'bezier/parents/'
bez_list_par = ['260430_1D_0955_parents_bezier.csv',
                '260430_1D_1755_parents_bezier.csv',
                '260430_2D_0105_parents_bezier.csv',
                '260325_2D_0935_parents_bezier.csv'
                ]
bez_path_compute = root + 'bezier/computed/'
bez_list_com = ['260430_1D_0955.bez',
                '260430_1D_1755.bez',
                '260430_2D_0105.bez',
                '260325_2D_0935.bez'
                ]

# heatmaps to store needed values
heat_path = root + 'heatmaps/'

heat_x = ['260505_1D_0955_x.csv',
          '260505_1D_1744_x.csv',
          '260505_2D_0105_x.csv',
          '260325_2D_0935_x.csv'
          ]
heat_y = ['260505_1D_0955_y.csv',
          '260505_1D_1744_y.csv',
          '260505_2D_0105_y.csv',
          '260325_2D_0935_y.csv'
          ]
growth = ['260505_1D_0955_1D_1755_complete.csv',
          '260505_1D_1744_2D_0105_complete.csv',
          '260505_2D_0105_2D_0935_complete.csv'
          ]
long = ['260505_1D_0955_1D_1755_long.csv',
        '260505_1D_1744_2D_0105_long.csv',
        '260505_2D_0105_2D_0935_long.csv'
        ]

#pair = 0  # <-- change THIS to load the meshes you want, { 0: 0, 1 | 1: 1,2 | 2: 2, 3 } -- timepoint sequence
pairs = [2]

for pair in pairs:  # can remove the loop and manually set 'pair' if you want to look at a single sample...
    
    sel = [pair, pair+1]  
    meshes = [mesh_path + msh_list[x] for x in sel]
    bez_parents = [bez_path_parents + bez_list_par[x] for x in sel]
    parents = parent_path + parent_list[pair]
    bez_compute = [bez_path_compute + bez_list_com[x] for x in sel]
    heats = {'x': [heat_path + 'X/' + heat_x[x] for x in sel],
             'y': [heat_path + 'Y/' + heat_y[x] for x in sel],
             'g': heat_path + 'GROWTH/' + growth[pair],
             'l': heat_path + 'LONG/' + long[pair],
             }
    
    # ---- Compute
    
    # reset system
    Process.Mesh__System__Reset('0')
    Process.Mesh__System__Reset('1')
    
    # compute distances from bezier (cartesian, geodesic)
    for s in range(2):
        Process.Stack__System__Set_Current_Stack('Main', str(s))
        Process.Mesh__System__Load(meshes[s], 'no', 'no', str(s))
        Process.Mesh__Selection__Unselect()
        Process.Mesh__Heat_Map__Analysis__Cell_Analysis_2D('Yes')
        
        # compute new bezier (we need to know which cells we use as the reference line)
        Process.Mesh__Lineage_Tracking__Load_Parents(bez_parents[s], 'CSV', 'No')
        Process.Mesh__Lineage_Tracking__Select_Parents('3', 'No')
        Process.Mesh__Lineage_Tracking__Set_Parent('1')
        Process.Misc__Bezier__Bezier_From_Parent_Label('Euclidean', 'No')
        Process.Misc__Bezier__Save_Bezier(bez_compute[s])
        Process.Mesh__Selection__Unselect()
        
        # computing cell coordinates
        Process.Mesh__Heat_Map__Measures__Location__Bezier_Line_Coord('No')  # stores x value along bezier
        Process.Mesh__Heat_Map__Actions__Heat_Map_Save(heats['x'][s])
        Process.Mesh__Heat_Map__Measures__Location__Distance_to_Bezier('Yes', 'No')  # stores y value along bezier
        Process.Mesh__Heat_Map__Actions__Heat_Map_Save(heats['y'][s])
    
    # activate show parents in mesh 2
    with open(view_file, 'r') as f:
        lines = f.readlines()
    lines[185] = 'SurfParents : true\n'
    with open(view_file, 'w') as f:
        f.writelines(lines)
    Process.Misc__System__Load_View(view_file)
    
    # compute longitudinal growth (the one which matters in contributing to curvature changes)
    Process.Mesh__Lineage_Tracking__Load_Parents(parents, 'CSV', 'No')
    Process.Stack__System__Set_Current_Stack('Main', '0')
    Process.Misc__Bezier__Load_Bezier(bez_compute[0])
    Process.Mesh__Cell_Axis__PDG__Check_Correspondence('No', 'No', 'No')
    Process.Mesh__Cell_Axis__Custom__Create_Bezier_Line_Directions('Longitudinal', 'Radial', 'Yes')
    Process.Mesh__Cell_Axis__PDG__Compute_Growth_Directions()
    Process.Mesh__Cell_Axis__PDG__Display_Growth_Directions('StretchCustomX', 'Auto', '1', '3', 'Both', 'white', 'red', '2.0', '2.0', '0.1', '0.0', 'No', '1.0')
    Process.Mesh__Unpublished__Heatmap_Stats('Heat Average', 'Labels')  # average heatmap
    Process.Mesh__Heat_Map__Actions__Heat_Map_Save(heats['l'])
