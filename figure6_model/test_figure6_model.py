import unittest
import numpy as np
from _figure6_model import circular_arc_change

class ArcGeometryTests(unittest.TestCase):
    def test_no_growth(self):
        k=np.array([-.002,0,.003])
        for sign in (-1,1):
            np.testing.assert_allclose(circular_arc_change(k,1,1,100,sign),0,atol=1e-17)

    def test_equal_side_stretches_preserve_curvature_at_fixed_thickness(self):
        # Fixed thickness: equal side stretch preserves radius; arc angle scales.
        k=np.array([-.002,0,.003]); lam=1.2
        for sign in (-1,1):
            np.testing.assert_allclose(circular_arc_change(k,lam,lam,100,sign),np.zeros_like(k),atol=1e-17)

    def test_known_concentric_arc(self):
        # Initial r=500, d=100; both angles .4 rad. Final r=400, angle .6 rad.
        # Derive stretches independently from actual side arc lengths.
        up=(400-50)*.6/((500-50)*.4)
        down=(400+50)*.6/((500+50)*.4)
        self.assertAlmostEqual(float(circular_arc_change(1/500,up,down,100)),1/400-1/500)

    def test_straight_differential_growth_and_sign(self):
        expected=2*(1.2-1.1)/(100*(1.2+1.1))
        self.assertAlmostEqual(float(circular_arc_change(0,1.1,1.2,100,1)),expected)
        self.assertAlmostEqual(float(circular_arc_change(0,1.1,1.2,100,-1)),-expected)

    def test_swapping_sides_and_orientation_preserves_pca_prediction(self):
        np.testing.assert_allclose(circular_arc_change(.002,1.1,1.2,100,1),
                                   circular_arc_change(.002,1.2,1.1,100,-1))

    def test_reject_invalid_geometry(self):
        for args in [(0,1,1,0),(.02,1,1,100),(0,-1,1,100),(np.nan,1,1,100)]:
            self.assertTrue(np.isnan(circular_arc_change(*args)))
        with self.assertRaises(ValueError): circular_arc_change(0,1,1,100,0)

if __name__=='__main__': unittest.main()
