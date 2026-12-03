"""High-fidelity F-16 aerodynamics: the NASA TP-1538 (Nguyen 1979) lookup-table
model, as reproduced in Stevens & Lewis and the open `nlplant.c` / AeroBench
simulations.

F16Hifi subclasses F16 and overrides only the aerodynamic-coefficient buildup
and the engine thrust; everything else -- the 6-DOF equations of motion,
trim_level() and the numerical linearize() -- is inherited unchanged. The
tables are held as the library's LookupTable1D / LookupTable2D blocks and
evaluated by calling their output() (bilinear / linear interpolation with
edge clipping), so the same interpolation code that wires into a diagram also
drives the aircraft here.

Table axes (degrees): alpha in [-10, 45] (12 pts), ``|beta|`` in [0, 30] (7 pts),
elevator in [-24, 24] (5 pts). Cl and Cn are odd in beta (evaluated at ``|beta|``
with the sign restored); the control-derivative tables (dlda, dldr, dnda,
dndr) are taken even in beta.
"""

import numpy as np

from .table import LookupTable1D, LookupTable2D
from .f16 import F16, B_REF, CBAR

__all__ = ["F16Hifi"]

# The tables below are transcribed from NASA TP-1538 with ONE ROW PER
# LINE, matching the printed tables so they can be checked against the
# reference by eye. `fmt: off` keeps the formatter from reflowing them
# into one number per line, which would make that impossible.
# fmt: off
# ---- breakpoints ------------------------------------------------------------
ALPHA_BP = np.array([-10., -5., 0., 5., 10., 15., 20., 25., 30., 35., 40., 45.])
BETA_BP = np.array([0., 5., 10., 15., 20., 25., 30.])
EL_BP = np.array([-24., -12., 0., 12., 24.])
ALT_BP = np.array([0., 10000., 20000., 30000., 40000., 50000.])
MACH_BP = np.array([0., 0.2, 0.4, 0.6, 0.8, 1.0])

# ---- aerodynamic tables (Nguyen TP-1538 / Stevens & Lewis) ------------------
# rows are the OUTER index in the reference C code; transposed to
# (alpha, el) or (alpha, |beta|) when building the LookupTable blocks.

# CX(alpha, el): rows = el, cols = alpha
_CX = np.array([
    [-.099, -.081, -.081, -.063, -.025, .044, .097, .113, .145, .167, .174, .166],
    [-.048, -.038, -.040, -.021, .016, .083, .127, .137, .162, .177, .179, .167],
    [-.022, -.020, -.021, -.004, .032, .094, .128, .130, .154, .161, .155, .138],
    [-.040, -.038, -.039, -.025, .006, .062, .087, .085, .100, .110, .104, .091],
    [-.083, -.073, -.076, -.072, -.046, .012, .024, .025, .043, .053, .047, .040],
])

# CZ(alpha): 1-D
_CZ = np.array([.770, .241, -.100, -.416, -.731, -1.053, -1.366, -1.646,
                -1.917, -2.120, -2.248, -2.229])

# Cm(alpha, el): rows = el, cols = alpha
_CM = np.array([
    [.205, .168, .186, .196, .213, .251, .245, .238, .252, .231, .198, .192],
    [.081, .077, .107, .110, .110, .141, .127, .119, .133, .108, .081, .093],
    [-.046, -.020, -.009, -.005, -.006, .010, .006, -.001, .014, .000, -.013, .032],
    [-.174, -.145, -.121, -.127, -.129, -.102, -.097, -.113, -.087, -.084, -.069, -.006],
    [-.259, -.202, -.184, -.193, -.199, -.150, -.160, -.167, -.104, -.076, -.041, -.005],
])

# Cl(alpha, beta): rows = |beta| (0..30), cols = alpha
_CL = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [-.001, -.004, -.008, -.012, -.016, -.019, -.020, -.020, -.015, -.008, -.013, -.015],
    [-.003, -.009, -.017, -.024, -.030, -.034, -.040, -.037, -.016, -.002, -.010, -.019],
    [-.001, -.010, -.020, -.030, -.039, -.044, -.050, -.049, -.023, -.006, -.014, -.027],
    [.000, -.010, -.022, -.034, -.047, -.046, -.059, -.061, -.033, -.036, -.035, -.035],
    [.007, -.010, -.023, -.034, -.049, -.046, -.068, -.071, -.060, -.058, -.062, -.059],
    [.009, -.011, -.023, -.037, -.050, -.047, -.074, -.079, -.091, -.076, -.077, -.076],
])

# Cn(alpha, beta): rows = |beta|, cols = alpha
_CN = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [.018, .019, .018, .019, .019, .018, .013, .007, .004, -.014, -.017, -.033],
    [.038, .042, .042, .042, .043, .039, .030, .017, .004, -.035, -.047, -.057],
    [.056, .057, .059, .058, .058, .053, .032, .012, .002, -.046, -.071, -.073],
    [.064, .077, .076, .074, .073, .057, .029, .007, .012, -.034, -.065, -.041],
    [.074, .086, .093, .089, .080, .062, .049, .022, .028, -.012, -.002, -.013],
    [.079, .090, .106, .106, .096, .080, .068, .030, .064, .015, .011, -.001],
])

# roll due to aileron dlda(alpha, |beta|): rows = |beta|, cols = alpha
_DLDA = np.array([
    [-.041, -.052, -.053, -.056, -.050, -.056, -.082, -.059, -.042, -.038, -.027, -.017],
    [-.041, -.053, -.053, -.053, -.050, -.051, -.066, -.043, -.038, -.027, -.023, -.016],
    [-.042, -.053, -.052, -.051, -.049, -.049, -.043, -.035, -.026, -.016, -.018, -.014],
    [-.040, -.052, -.051, -.052, -.048, -.048, -.042, -.037, -.031, -.026, -.017, -.012],
    [-.043, -.049, -.048, -.049, -.043, -.042, -.042, -.036, -.025, -.021, -.016, -.011],
    [-.044, -.048, -.048, -.047, -.042, -.041, -.020, -.028, -.013, -.014, -.011, -.010],
    [-.043, -.049, -.047, -.045, -.042, -.037, -.003, -.013, -.010, -.003, -.007, -.008],
])

# roll due to rudder dldr(alpha, |beta|)
_DLDR = np.array([
    [.005, .017, .014, .010, -.005, .009, .019, .005, -.000, -.005, -.011, .008],
    [.007, .016, .014, .014, .013, .009, .012, .005, .000, .004, .009, .007],
    [.013, .013, .011, .012, .011, .009, .008, .005, -.002, .005, .003, .005],
    [.018, .015, .015, .014, .014, .014, .014, .015, .013, .011, .006, .001],
    [.015, .014, .013, .013, .012, .011, .011, .010, .008, .008, .007, .003],
    [.021, .011, .010, .011, .010, .009, .008, .010, .006, .005, .000, .001],
    [.023, .010, .011, .011, .011, .010, .008, .010, .006, .014, .020, .000],
])

# yaw due to aileron dnda(alpha, |beta|)
_DNDA = np.array([
    [.001, -.027, -.017, -.013, -.012, -.016, .001, .017, .011, .017, .008, .016],
    [.002, -.014, -.016, -.016, -.014, -.019, -.021, .002, .012, .016, .015, .011],
    [-.006, -.008, -.006, -.006, -.005, -.008, -.005, .007, .004, .007, .006, .006],
    [-.011, -.011, -.010, -.009, -.008, -.006, .000, .004, .007, .010, .004, .010],
    [-.015, -.015, -.014, -.012, -.011, -.008, -.002, .002, .006, .012, .011, .011],
    [-.024, -.010, -.004, -.002, -.001, .003, .014, .006, -.001, .004, .004, .006],
    [-.022, .002, -.003, -.005, -.003, -.001, -.009, -.009, -.001, .003, -.002, .001],
])

# yaw due to rudder dndr(alpha, |beta|)
_DNDR = np.array([
    [-.018, -.052, -.052, -.052, -.054, -.049, -.059, -.051, -.030, -.037, -.026, -.013],
    [-.028, -.051, -.043, -.046, -.045, -.049, -.057, -.052, -.030, -.033, -.030, -.008],
    [-.037, -.041, -.038, -.040, -.040, -.038, -.037, -.030, -.027, -.024, -.019, -.013],
    [-.048, -.045, -.045, -.045, -.044, -.045, -.047, -.048, -.049, -.045, -.033, -.016],
    [-.043, -.044, -.041, -.041, -.040, -.038, -.034, -.035, -.035, -.029, -.022, -.009],
    [-.052, -.034, -.036, -.036, -.035, -.028, -.024, -.023, -.020, -.019, -.016, -.010],
    [-.062, -.034, -.027, -.028, -.027, -.027, -.023, -.023, -.019, -.009, -.025, -.010],
])

# damping derivatives, each a 1-D function of alpha
_DAMP = {
    "Cxq": [-.267, -.110, .308, 1.34, 2.08, 2.91, 2.76, 2.05, 1.50, 1.49, 1.83, 1.21],
    "Cyr": [.882, .852, .876, .958, .962, .974, .819, .483, .590, 1.21, -.493, -1.04],
    "Cyp": [-.108, -.108, -.188, .110, .258, .226, .344, .362, .611, .529, .298, -2.27],
    "Czq": [-8.80, -25.8, -28.9, -31.4, -31.2, -30.7, -27.7, -28.2, -29.0, -29.8, -38.3, -35.3],
    "Clr": [-.126, -.026, .063, .113, .208, .230, .319, .437, .680, .100, .447, -.330],
    "Clp": [-.360, -.359, -.443, -.420, -.383, -.375, -.329, -.294, -.230, -.210, -.120, -.100],
    "Cmq": [-7.21, -.540, -5.23, -5.26, -6.11, -6.64, -5.69, -6.00, -6.20, -6.40, -6.60, -6.00],
    "Cnr": [-.380, -.363, -.378, -.386, -.370, -.453, -.550, -.582, -.595, -.637, -1.02, -.840],
    "Cnp": [.061, .052, .052, -.012, -.013, -.024, .050, .150, .130, .158, .240, .150],
}

# engine thrust tables [alt][mach], lb
_TIDLE = np.array([
    [1060, 670, 880, 1140, 1500, 1860],
    [635, 425, 690, 1010, 1330, 1700],
    [60, 25, 345, 755, 1130, 1525],
    [-1020, -710, -300, 350, 910, 1360],
    [-2700, -1900, -1300, -247, 600, 1100],
    [-3600, -1400, -595, -342, -200, 700],
])
_TMIL = np.array([
    [12680, 9150, 6200, 3950, 2450, 1400],
    [12680, 9150, 6313, 4040, 2470, 1400],
    [12610, 9312, 6610, 4290, 2600, 1560],
    [12640, 9839, 7090, 4660, 2840, 1660],
    [12390, 10176, 7750, 5320, 3250, 1930],
    [11680, 9848, 8050, 6100, 3800, 2310],
])
_TMAX = np.array([
    [20000, 15000, 10800, 7000, 4000, 2500],
    [21420, 15700, 11225, 7323, 4435, 2600],
    [22700, 16860, 12250, 8154, 5000, 2835],
    [24240, 18910, 13760, 9285, 5700, 3215],
    [26070, 21075, 15975, 11115, 6860, 3950],
    [28886, 23319, 18300, 13484, 8642, 5057],
])

# fmt: on


class F16Hifi(F16):
    """F-16 with the NASA TP-1538 lookup-table aerodynamics and thrust,
    interpolated by the library's LookupTable blocks. See the module
    docstring; inherits the EOM, trim_level() and linearize() from F16."""

    def __init__(self, x0=None, name=None):
        super().__init__(x0=x0, name=name or "F16hifi")
        # 2-D tables over (alpha, el)
        self._cx = LookupTable2D(ALPHA_BP, EL_BP, _CX.T)
        self._cm = LookupTable2D(ALPHA_BP, EL_BP, _CM.T)
        self._cz = LookupTable1D(ALPHA_BP, _CZ)
        # 2-D tables over (alpha, |beta|)
        self._cl = LookupTable2D(ALPHA_BP, BETA_BP, _CL.T)
        self._cn = LookupTable2D(ALPHA_BP, BETA_BP, _CN.T)
        self._dlda = LookupTable2D(ALPHA_BP, BETA_BP, _DLDA.T)
        self._dldr = LookupTable2D(ALPHA_BP, BETA_BP, _DLDR.T)
        self._dnda = LookupTable2D(ALPHA_BP, BETA_BP, _DNDA.T)
        self._dndr = LookupTable2D(ALPHA_BP, BETA_BP, _DNDR.T)
        # damping derivatives, 1-D over alpha
        self._damp = {
            k: LookupTable1D(ALPHA_BP, np.asarray(v, float)) for k, v in _DAMP.items()
        }
        # thrust, 2-D over (alt, mach)
        self._t_idle = LookupTable2D(ALT_BP, MACH_BP, _TIDLE)
        self._t_mil = LookupTable2D(ALT_BP, MACH_BP, _TMIL)
        self._t_max = LookupTable2D(ALT_BP, MACH_BP, _TMAX)

    @staticmethod
    def _v1(tbl, x):
        return float(tbl.output(0.0, np.array([x]))[0])

    @staticmethod
    def _v2(tbl, x, y):
        return float(tbl.output(0.0, np.array([x, y]))[0])

    def aero_coefficients(self, alpha, beta, de, da, dr, P, Q, R, vt):
        adeg = np.degrees(alpha)
        bdeg = np.degrees(beta)
        abeta = abs(bdeg)
        sgn = np.sign(beta) if beta != 0 else 0.0
        el = np.degrees(de)
        dail = np.degrees(da) / 20.0
        drud = np.degrees(dr) / 30.0

        # base body-axis coefficients
        cx = self._v2(self._cx, adeg, el)
        cz = self._v1(self._cz, adeg) * (1.0 - beta * beta) - 0.19 * (el / 25.0)
        cm = self._v2(self._cm, adeg, el)
        cy = -0.02 * bdeg + 0.021 * dail + 0.086 * drud
        cl = (
            sgn * self._v2(self._cl, adeg, abeta)
            + self._v2(self._dlda, adeg, abeta) * dail
            + self._v2(self._dldr, adeg, abeta) * drud
        )
        cn = (
            sgn * self._v2(self._cn, adeg, abeta)
            + self._v2(self._dnda, adeg, abeta) * dail
            + self._v2(self._dndr, adeg, abeta) * drud
        )

        # dynamic (rate-damping) terms
        d = self._damp
        b2v = B_REF / (2.0 * vt)
        c2v = CBAR / (2.0 * vt)
        cx += c2v * Q * self._v1(d["Cxq"], adeg)
        cz += c2v * Q * self._v1(d["Czq"], adeg)
        cm += c2v * Q * self._v1(d["Cmq"], adeg)
        cy += b2v * (self._v1(d["Cyr"], adeg) * R + self._v1(d["Cyp"], adeg) * P)
        cl += b2v * (self._v1(d["Clr"], adeg) * R + self._v1(d["Clp"], adeg) * P)
        cn += b2v * (self._v1(d["Cnr"], adeg) * R + self._v1(d["Cnp"], adeg) * P)
        return cx, cy, cz, cl, cm, cn

    def engine_thrust(self, powr, h, mach, rho):
        tmil = self._v2(self._t_mil, h, mach)
        if powr < 50.0:
            tidl = self._v2(self._t_idle, h, mach)
            return tidl + (tmil - tidl) * powr * 0.02
        tmax = self._v2(self._t_max, h, mach)
        return tmil + (tmax - tmil) * (powr - 50.0) * 0.02
