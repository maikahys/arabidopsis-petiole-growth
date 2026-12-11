@author: Benjamin Lapointe

Purpose of these scripts is to compute the positions of cells relative to a bezier,
as well as their growth parallel to it.
The bezier is used as a heuristic to capture the curvature of the leaf petiole,
whilst the position of cells relative to it will be used to compute the gradient at
relative bezier positions -- using the labeling of cells as above or below the petiole midline 
(approximately the position of the bezier).

Then, relating the change of curvature of the midline with the gradient of parallel growth, we aim to validate whether the behaviour of the petiole corresponds to what would be expected from normal differential growth.

